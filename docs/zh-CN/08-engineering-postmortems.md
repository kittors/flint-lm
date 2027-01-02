# 第 08 章：工程攻坚、排雷实录与全链路演进路径

[**English**](../en/08-engineering-postmortems.md) | **简体中文** · [← 返回中文 README](../../README.zh-CN.md)

---

从零用纯 C++20 和 CUDA 写完一整套文本大模型，顺风顺水的部分很少，卡住进度的全是底层硬骨头。这一章按时间顺序记录我们在 RTX PRO 6000 共享生产卡上真实撞过的 7 个坑、定位证据、具体改法，以及整个项目从第一行代码走到 6.55B 满血训练的完整路径。

<p align="center">
  <img src="../assets/evolution_roadmap.svg" alt="图 9：FlintLM 吞吐三连跳与全链路工程演进路线" width="100%"/>
</p>

---

## 1. 共享生产卡上的死锁：NVML 礼让把自己锁死了

**现象。** 这台 RTX PRO 6000 96 GiB 服务器平时跑着 Qwen4、Unlimited-OCR-2、PaddleOCR-VL、Milvus、BGE 和语音服务，总共占掉约 68 GiB 显存。为了不拖慢白天线上接口，我们在 `src/common/nvml_guard.cpp` 里加了算力礼让逻辑：只要 GPU 利用率超过 50%，训练每走一步就休眠让道。第一次上真机试跑，训练刚起步就开始不停休眠，吞吐掉到不到原来的一半。

**根因。** 初版代码调用 `nvmlDeviceGetUtilizationRates()` 读整卡 SM 利用率。我们自己的训练进程把 GPU 打到 99% 时，守卫分不清这 99% 是线上服务占的还是自己占的，结果自己把自己限流了。

**解法。** 在 commit `bd6b4e0` 里改成 `nvmlDeviceGetProcessUtilization()` 按 PID 拉取每个活跃进程的 SM 占用，显式排除当前 `getpid()` 之后再求和。只有在其他进程真实占用超过阈值，或宿主机剩余显存低于 4 GiB 时，才在优化器步间短暂休眠。另外在启动阶段通过静态 `MemoryArena` 先向 `NvmlGuard::check_allocation_allowed()` 报备总字节数，硬上限写死 15 GiB，超额直接在 `cudaMalloc` 之前报错退出。实跑证明，2,600 步 125M 预训练只在宿主机突发流量时触发过 5 次礼让，累计 1.2 秒；2,100 步 320M 预训练只触发过 1 次 200 毫秒礼让，全程零 OOM。

---

## 2. FlashAttention-2 在 Blackwell 上三次推倒重写（28.5 TF 到 192.6 TF）

**现象。** `Flint-320M` 初版跑通之后，整卡功耗才刚摸到 240 W，吞吐卡在 28.0K tok/s。用 CUDA Events 逐算子切时间，80% 的时间全堵在注意力前反向里，GEMM 反而只占小头。

**定位细节。** 在这台非特权容器/用户环境里直接跑 `ncu` 会报 `ERR_NVGPUCTRPERM`，无法读取硬件性能计数器。我们没有盲猜，而是改用三套无特权限制的工具交叉验证：
1. 编译时打开 `-Xptxas=-v`，逐个内核看寄存器用量、本地内存溢出字节（spill）和共享内存大小。
2. 在测试二进制里调 `cudaOccupancyMaxActiveBlocksPerMultiprocessor`，拿每个 SM 实际驻留的 Block 数。
3. 用双缓冲 CUDA Events 测冷热态延迟，与理论 FLOPs 和 1,792 GB/s GDDR7 带宽算比值。

**三次演进路径。**
1. **v1 朴素分块**：直接把中间分块落进共享内存做标量乘加，320M 吞吐只有 28.0K tok/s。
2. **v2 4-Warp 寄存器常驻**（commit `d80e91d`）：改用 4 个 Warp 协作驻留寄存器，消除反向里对 `dK`/`dV` 的全局 `atomicAdd` 争用，做到 0 字节本地内存溢出。320M 吞吐翻倍到 57.3K tok/s，125M 甚至在 `step 400` 断点续训热切过去，从 115.2K 直接跳到 145.8K tok/s。但注意力反向仍停在 28.53 TFLOPS，离 Blackwell 张量核峰值差得远。
3. **v3 PTX Tensor Core 重写**（commit `3cc9cf5`）：干掉标量乘加，在 `src/kernels/flash_attn.cu` 里直接写内联 PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`，配共享内存 XOR Swizzle 消除 Bank Conflict，同时给 `cuBLASLt` 加上描述符缓存，把 QK-Norm 改成 `nv_bfloat162` 向量化读写。实测结果：前向冲到 **192.6 TFLOPS**，反向冲到 **121.3 TFLOPS**，占用率稳定在每 SM 2 到 3 个 Block，全程通过 `compute-sanitizer` 的 `memcheck`、`racecheck`、`initcheck` 零报错。

---

## 3. 320M 预训练再提速 56%：选择性激活检查点与异步 Loss

**现象。** 换上 FlashAttention-2 v3 后，320M 用全层重算（`--ckpt-every-k 1`）跑在 72.9K tok/s，进程总显存只占 7.89 GiB。离 14 GiB 安全水位还空着 6 GiB，显卡却在反向传播里白白把 32 层前向全部重算了一遍，多花了约三分之一算力。

**解法。** 在 `src/model/transformer.cu`（commit `ee75d60`）里做了三处改动：
1. **选择性激活检查点**：支持 `--ckpt-every-k <N>`（`0` 为全缓存零重算，`1` 为全重算，`k>=2` 为每隔 k 层重算一次）和 `--auto-ckpt` 自动探测。即便开全缓存，我们在反向时仍用 0.11 毫秒重算 SwiGLU 激活，这一手直接省掉 1.31 GiB 显存，让 32 层全部塞进 12.28 GiB，稳稳留在 14 GiB 安全线内。
2. **合并残差和 RMSNorm 反向**：用 `uint4` 8 路向量残差加配上 `fused_residual_rmsnorm_backward`，少跑一遍全局显存读写。
3. **3 槽位异步 Step Loss**：以前每个 Micro-Batch 结束都要同步主机取标量 Loss，打断 GPU 流水线。改成 3 槽位固定锁页缓冲异步回读后，彻底消除了主机等待气泡。

**实测结果。** `Flint-320M` 在 `T=1024, B=8, GA=8, k=0` 下稳态吞吐拉到 **89,660 tok/s**（相对初代 28.0K 提速 **3.20 倍**，显存 12.28 GiB），`T=2048` 退火也冲到 **80,063 tok/s**。验证梯度等价性：`k=0` 和 `k=1` 的 FP32 梯度最大绝对差只有 `3.73e-09`，前 3 步 Loss 逐位一致。

---

## 4. 零 Python 读取 Parquet 与 13-gram 防数据污染

**现象。** HuggingFace 上主流开源高质量语料（FineWeb-Edu、Cosmopedia、Wikipedia、中文教育语料）几乎全以 Parquet 格式分发，压缩方式混用 Snappy 和 Zstd。如果为了读数据把 Python 和 PyArrow 搬进来，纯 C++ 零依赖的承诺就破功了。

**解法。** 在 `src/data/` 下用纯 C++20 直接写了一个轻量原生 Parquet 读取器（commit `3b978ef`）：按字节偏移解析文件尾部的 Thrift Compact 协议元数据，实现 Plain、Dictionary 和 RLE/Bit-Packed 解码，调用系统静态/动态链接库解压 Snappy 和 Zstd 数据页。在 24 核 Ultra 9 285K 上，端到端读取加清洗吞吐超过 **220 MB/s**，整个 9.35B 语料从 37 GiB 原始文件清洗、去重到 20 核 BPE 打包成 `.fbin` 分片，几分钟全部跑完。

**防污染实证。** 我们把 WikiText-2、HellaSwag、PIQA、ARC-Easy、C-Eval 等评测集提前建了 13-gram 哈希表，在去重阶段直接扫描全部训练语料。仅在 Wave 3 的 9.35B 语料准备中，就真实拦下了 **2,894 篇**包含评测集片段的文档（其中仅英文维基就拦下 875 篇 WikiText-2 重叠段落），保证最终评测 PPL 干净可信。

---

## 5. 125M 初版 DPO 正样本负漂移诊断与 320M 根治

**现象。** `Flint-125M` 跑完第一轮 DPO（`lr = 1.5e-5`，`sft_reg = 0.05`，偏英文的偏好对）后，虽然 Reward Margin 拉开了，但拆开日志看发现正样本隐式奖励掉成了负数（`reward_w = -0.525`）。模型不是学会了把好答案的概率抬高，而是靠把坏答案狠狠压到 `-3.069` 以下刷高了差值。直接后果是 125M 的 JSON 合法率从 SFT 的 20% 跌回 0%，中文提问也常飘成英文编号列表。

**解法。** 在 `Flint-320M` 上同时动了三个旋钮：
1. 把学习率降为原来的三分之一（`5e-6`），减缓策略偏离参考模型的速度。
2. 把 RPO 风格的正样本 NLL 锚定权重 `sft_reg` 提高 5 倍（`0.05` 升到 `0.25`），强行锁住好答案的似然值。
3. 写纯 C++20 配平器产出 1:1 严格中英均衡的 `dpo_320m_balanced.jsonl`（19,452 对）。

**结果。** 320M DPO 收官时 `reward_w = +0.4161`、`reward_l = -0.7000`、`reward_margin = +1.1161`、`reward_acc = 93.75%`，负漂移彻底消失，JSON 合法率与 Schema 遵从率稳稳保住 100%。

---

## 6. 320M 初版 SFT 暴露的“嵌套 JSON 复读病毒”与去偏科修复

**现象。** 320M v1 在结构化 JSON 评测上拿了 100% 合法率，但在真机人工抽测日常中文对话时露了馅：碰到普通科普或翻译问题，模型偶尔也会莫名其妙开始吐带多层嵌套数组的对象 JSON，甚至在长句里陷入复读。

**定位。** 回查 `sft_320m_hq.jsonl` 数据构成发现两个问题：一是 JSON 样本占比拉得太高（30%），把小模型的输出先验拉偏了；二是部分开源函数调用数据里混了多层嵌套对象数组和伪 JSON 文本，小模型容量有限，极易过拟合这种强格式模板。

**解法。** 在 Phase 2.2 里彻底返工了后训练数据与采样管线：
1. 新增 `flint data prepare-sft-v2`（commit `3afc6be` 及后续更新），用纯 C++ 严格过滤掉 1,146 条嵌套/伪 JSON 和 BIO 序列标注垃圾，把严格扁平 KV JSON 压回 **11.8%**，补足中文问答（COIG）、实用改写摘要（Firefly）与高质量代码问答（CodeAlpaca + Python-18k），产出 82,021 条干净底池。
2. 零 Python 手写纯 POSIX Socket 并发蒸馏引擎 `flint distill`（`src/align/distill.cpp`），错峰调用宿主机本地 `:5000` 的 Qwen4-35B，透传 `"reasoning_effort": "none"` 并双保险剔除 `<think>` 标签，生成 6,000 条黄金双语对话与 6,000 条简体结构化教材，融合成 **93,613 条**均衡 `sft_320m_v2_distilled.jsonl`。
3. 在推理引擎中将默认重复惩罚调至 `rep_penalty = 1.12`，并加入 `--batch-jsonl` 批量导出学生模型真实错题，用来跑 On-Policy 纠偏 DPO。

---

## 7. 全链路工程演进路径总览

为了避免一上来就盲目挂机几天结果最后发现底层有 Bug，整个项目按 5 个可验证阶段递进推进，每个阶段都先过自动化测试与人工抽检，再进入下一阶段：

| 阶段 | 核心交付与目标 | 显存实测 | 关键指标 / 过关证据 |
| :--- | :--- | :---: | :--- |
| **M0 骨架与守卫** | 多 SM `Makefile`、四大二进制头契约、按 PID NVML 守卫 | `0 MiB` | `make test-m0` 全过，拦截 >15 GiB 申请 |
| **M1 数据与分词** | 24 核纯 C++ Parquet/JSONL 清洗去重、32K Byte-Level BPE | CPU 仅用内存 | 72/72 单测 PASS，编码 411 MB/s，18.97s 训完词表 |
| **M2 算子攻坚** | 12 组前反向 CUDA 算子、FA-2 v1 → v2 → v3、W4A16 GEMV | `≤ 8 GiB` | 97/97 FP64 与梯度校验，三连 Sanitizer 0 错，GEMM 292.5 TF |
| **M3–M4 闭环验证** | `Flint-125M` (0.34B tok) 与 `Flint-320M v1` (0.275B tok) 全周期 | `3.91 / 7.89 GiB` | 跑通 Pretrain → Anneal → SFT → DPO → 量化 → SSE 推理（2,057 / 787 tok/s） |
| **Phase 2 满血升级** | 选择性检查点 (89.7K tok/s)、9.35B 无污染语料、12K Qwen4 蒸馏、6.55B 预训练 + On-Policy DPO | `12.28 GiB` | 预训练速率较初版提速 3.20×，跨越 Chinchilla 6.4B 下限，冲刺真实可用对话体验 |

如果你打算在自己的显卡上复刻，建议同样按这条路径走：先花 10 分钟跑完 `make test-m0 && make tests` 确认本地算子与显存上限，再跑 1 小时 `Flint-125M` 走通全流程，确认 Loss 曲线、SFT 停机和 HTTP SSE 全部正常后，再切到 `Flint-320M` 挂机吃满长语料。
