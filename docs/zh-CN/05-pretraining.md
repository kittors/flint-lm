# 第 05 章 — 预训练引擎：混合精度、激活重计算与真实收敛实录

[**English**](../en/05-pretraining.md) | **简体中文** · [← 返回中文 README](../../README.zh-CN.md)

---

## 1. 设计动机与端到端预训练架构

一个生产级预训练循环必须在绝不泄漏显存、绝不饿死 Tensor Core 的前提下同时解决四个系统难题：确定性静态显存分配、异步主机到设备数据流、无损 BF16/FP32 混合精度优化，以及比特级精确的断点续训。

**FlintLM** 仅用四个纯 C++20/CUDA 模块（`src/model/memory_arena.{hpp,cu}`、`src/model/transformer.{hpp,cu}`、`src/train/dataloader.{hpp,cu}`、`src/train/trainer.cu`）就实现了完整预训练引擎——零 Python、零 PyTorch，且**训练步循环内部 0 次动态 `cudaMalloc`**。

```mermaid
flowchart LR
    FBIN[".fbin 语料分片 (mmap 零拷贝)"] --> DL["异步 Pinned DataLoader (双缓冲 + cudaEvent H2D)"]
    DL --> FWD["前向传播 (BF16 Tensor Core + 仅存 L 层边界输入)"]
    FWD --> CE["融合分块交叉熵 (原地 BF16 dLogits 零临时缓冲)"]
    CE --> BWD["反向传播 (逐层激活重计算 -> FP32 dWeight 累加)"]
    BWD --> CLIP["设备端全局梯度裁剪 + 融合 AdamW (FP32 主权重/m/v -> BF16)"]
    CLIP --> NVML["NvmlGuard 按 PID 礼让 + 结构化 TSV 日志 + .fckpt"]
```

### 核心系统组件
1. **静态 `MemoryArena`（`src/model/memory_arena.{hpp,cu}`）**：启动前按 256 字节对齐精确汇总权重、FP32 主权重、FP32 梯度、AdamW `m/v`、激活检查点边界、单层重计算暂存区与 cuBLASLt 工作区，统一通过 `NvmlGuard::check_allocation_allowed()` 审核后一次连续申请；超限则在**触碰显存前**优雅拒绝。
2. **双缓冲 Pinned DataLoader（`src/train/dataloader.{hpp,cu}`）**：通过 `FbinReader` 零拷贝 `mmap` 映射 `.fbin` 语料分片，后台线程预取 Micro-Batch 至锁页内存（`cudaHostAlloc`），并通过 `cudaEvent` 异步衔接 H2D DMA，彻底掩盖磁盘与主机拷贝开销。
3. **选择性激活重计算 + 零气泡异步 Loss（`src/model/transformer.cu`）**：支持 `--ckpt-every-k <N>`（`0` = 零重算最快、`1` = 全层重算、`k >= 2` = 每 $k$ 层重算一次）与 `--auto-ckpt`（`choose_best_ckpt_k` 自动试探 `0/8/5/4/3/2/1`），在 14 GiB 静态安全水位内用富余显存换取高达 +56% 端到端提速，且保持**机器精度级 FP32 梯度等价**（`test_engine` 实测 `max |k1 - k0| = 3.73e-09`）。配套 `uint4` 8 路残差加、`fused_residual_rmsnorm_backward` 与 3 槽位异步 `fetch_step_loss()` 彻底消除 Micro-Batch 间主机同步气泡。
4. **Warmup → Cosine → Linear 退火调度（`src/train/trainer.cu`）**：线性预热后按余弦平滑衰减至中间平台（`max(min_lr, 0.25 * max_lr)`），末段线性退火至 `min_lr`；并提供独立 `--anneal-only` 模式支持高质量语料长上下文扩展退火（如 `T = 1024 → T = 2048` 切换至 `anneal_hq.fbin`）。
5. **比特级精确断点续训（`.fckpt`）**：完整持久化 `step`、`tokens_seen`、`data_cursor`、`rng_seed` 与连续 FP32 主权重/`m`/`v`，`--resume latest.fckpt` 恢复后的 logits 误差严格为 `0.000000`（`test_engine` 验收）。

---

## 2. 双模型真实预训练与退火收敛曲线（`kzhy`, Blackwell `sm_120a`）

下图所有曲线均由 `kzhy`（**NVIDIA RTX PRO 6000 Blackwell**，`325W` Max-Q TDP，CUDA `13.2.51`，`g++ 13.3`）真实产出的 `runs/flint_{125m,320m}/{pretrain/train_log.tsv,anneal/anneal_log.tsv}` 逐点绘制，**两轮完整闭环均保持 0 NaN、0 Inf、0 OOM**。

<p align="center">
  <img src="../assets/pretrain_curves.svg" alt="图 6：Flint-125M 与 Flint-320M 真实预训练及 T=2048 退火收敛曲线" width="100%"/>
</p>

### 2.1 Flint-125M 第一闭环：完整预训练、FA-2 v2 热切与退火（`340.79M` Tokens）

- **主预训练（`T = 1024`, `B = 16`, `GA = 8`, `2,400 步 = 314.57M` tokens）**：
  - **真机在线算子热切换（`step 400`）**：前 `400` 步采用 FlashAttention-2 v1 稳态跑在 `115.2–115.9K tok/s`；在 `step 400` 从 `latest.fckpt` 无缝 `--resume` 热切至 4-Warp 寄存器常驻 **FlashAttention-2 v2（`sm_120a`）** 二进制后，吞吐瞬间跃升至 **`143.6K–145.8K tok/s`（+26.5%）**（有效 $6N$ 算力 `107.3 TFLOPS`、含重计算 $8N$ 实际算力 **`~143.1 TFLOPS`**）。
  - **共享生产卡零干扰实证**：全程 2,600 步进程总 VRAM 死锁 **`4,008 MiB`（`3.91 GiB`）**（远低于 `15 GiB` 硬上限）；同卡线上突发流量时 `NvmlGuard` 精准礼让 5 次（累计仅 `1.2 s`）随即自动恢复。
- **高质量 `T = 2048` 退火（`B = 8`, `GA = 8`, `200 步 = 26.21M` tokens，`anneal_hq.fbin`）**：
  - `T = 2048` 稳态吞吐达 **`113.3K tok/s`**（较 v1 `67.3K` 提速 **`1.68×`**），将留出困惑度进一步压低至 **`en_val = 87.41`** 与 **`zh_val = 42.57`**。

| Flint-125M 步数 | 累计 Token | 阶段与序列长度 | 训练 Loss | `en_val` Loss / PPL (C4) | `zh_val` Loss / PPL | 吞吐 (`tok/s`) | 进程总 VRAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `step 1` | `0.13M` | 预训练（`T=1024`, FA-2 v1） | `10.5611` | `10.4730` / `35,349` | `10.5097` / `36,670` | `100.7K` | `4,008 MiB` |
| `step 400` | `52.43M` | 热切换 → **FA-2 v2** | `4.8158` | `5.7402` / `311.13` | `5.8690` / `353.90` | `115.2K → 145.8K` | `4,008 MiB` |
| `step 1200` | `157.29M` | 预训练（`T=1024`, FA-2 v2） | `3.3156` | `4.7703` / `117.95` | — | `143.7K` | `4,008 MiB` |
| `step 2400` | `314.57M` | 预训练完成（`T=1024`） | `3.0058` | `4.5113` / `91.04` | `3.8192` / `45.57` | `143.6K` | `4,008 MiB` |
| **`anneal 200`** | **`340.79M`** | **高质量退火（`T=2048`）** | **`2.95–3.41`** | **`4.4706` / `87.41`** | **`3.7511` / `42.57`** | **`113.3K` (`1.68×`)** | **`4,008 MiB`** |

### 2.2 Flint-320M 主力旗舰第二闭环：深窄架构缩放律实证（`275.25M` Tokens）

32 层深窄旗舰版 **Flint-320M**（`319.35M` 参数）在 `pretrain_320m_train.fbin`（`3.943B` 不重复语料）与 `anneal_hq.fbin`（`512.34M`）上 0 错误完跑全部 2,100 步（总墙钟 `5,188 s`），全程 **0 NaN、0 OOM、仅触发 1 次 `200 ms` 瞬时礼让**：
- **静态显存与持续算力**：静态 Arena `7,457.95 MiB`，进程总显存死锁 **`8,076 MiB`（`7.89 GiB`）**——距 `14 GiB` 安全档留有 **`> 6.1 GiB`** 充裕余量。预训练稳态吞吐 **`57.3K–58.6K tok/s`**（较 v1 `28.0K` 提速 **`2.10×`**），在 `325W` Max-Q 功耗墙内跑出 **`109.8 TFLOPS`**（$6N$）/ **`146.4 TFLOPS`**（含重计算 $8N$）；`T = 2048` 退火稳态 **`45.9K tok/s`**（`1.64×` vs v1）。
- **教科书级深窄架构缩放优势**：仅训到 `step 1000`（**`131.07M` tokens**），Flint-320M 的 `en_val PPL` 就降至 **`85.10`**——**仅用 125M 不足四成的 Token（2.6× 更少数据）便全面反超 125M 341M 退火终值（`87.41`）！** `step 1050` 遭遇 `grad_norm = 18.11` 尖刺被 `grad_clip = 1.0` 完美吸收且零发散，最终收官于 **`en_val PPL = 61.47`**（`pretrain s1800`）与 **`62.56` / `zh_val = 46.10`**（`T = 2048` 退火——英文较 125M 暴降 **`-24.85 PPL`**，`WikiText-2` 从 `66.59` 暴降至 **`45.02`**！）。

| Flint-320M 步数 | 累计 Token | 阶段与序列长度 | 训练 Loss | `en_val` Loss / PPL (C4) | `zh_val` Loss / PPL | 吞吐 (`tok/s`) | 进程总 VRAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `step 1` | `0.13M` | 预训练（`T=1024`, FA-2 v2） | `10.5615` | `10.4364` / `34,077` | — | `54.5K` | `8,076 MiB` |
| `step 200` | `26.21M` | 预训练（`T=1024`, FA-2 v2） | `6.4487` | `6.1027` / `447.07` | — | `57.4K` | `8,076 MiB` |
| `step 600` | `78.64M` | 预训练（`T=1024`, FA-2 v2） | `4.5494` | `5.0390` / `154.31` | `5.403` / `222.15` | `57.3K` | `8,076 MiB` |
| **`step 1000`** | **`131.07M`** | **反超 125M 退火终值（`87.41`）！** | `4.0650` | **`4.4438` / `85.10`** | — | `57.3K` | `8,076 MiB` |
| `step 1600` | `209.72M` | 预训练（`T=1024`, FA-2 v2） | `3.7296` | `4.1828` / `65.55` | `4.037` / `56.65` | `57.4K` | `8,076 MiB` |
| **`step 1800`** | **`235.93M`** | **预训练完成（`T=1024`）** | `3.7319` | **`4.1186` / `61.47`** | `3.984` / `53.71` | **`57.3K`** | **`8,076 MiB`** |
| **`anneal 300`** | **`275.25M`** | **高质量退火（`T=2048`）** | **`3.1728`** | **`4.1361` / `62.56`** | **`3.8308` / `46.10`** | **`45.9K` (`1.64×`)** | **`8,076 MiB`** |

### 2.3 Phase 2.1 系统吞吐突破：FA-2 v3 + 选择性激活重计算（`89.7K tok/s`, 较 v1 提速 `3.20×`）

将 **FlashAttention-2 v3**（`src/kernels/flash_attn.cu`，高达 `192.6 TFLOPS`）与**选择性激活重计算**（仅在反向用 `0.11 ms` 重算 SwiGLU 省下 `1.31 GiB`）、`fused_residual_rmsnorm_backward` 及零气泡异步 Step Loss 叠加后，在严守 `14 GiB` 安全红线内实现跨越式提速：

| Flint-320M 配置（`sm_120a`, FA-2 v3） | 缓存层数 | 稳态实测吞吐 | 有效算力 (`6N`) | 相对 Phase 1 (`57.3K` / `45.9K`) | 进程总 VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `T=1024, B=16, GA=4, --ckpt-every-k 1` *（全重算）* | `0 / 32` | `72,888 tok/s` | `139.7 TFLOPS` | `+27.2%` | `8,076 MiB` (`7.89G`) |
| `T=1024, B=16, GA=4, --ckpt-every-k 2` | `16 / 32` | `80,550 tok/s` | `154.3 TFLOPS` | `+40.6%` | `13,676 MiB` (`13.36G`) |
| `T=1024, B=10, GA=6, --auto-ckpt` (`k=8`) | `28 / 32` | `86,108 tok/s` | `165.0 TFLOPS` | `+50.3%` | `13,510 MiB` (`13.19G`) |
| **`T=1024, B=8, GA=8, --ckpt-every-k 0` *（零重算）*** | **`32 / 32`** | **`89,660 tok/s`** | **`171.8 TFLOPS`** | **`+56.5%`（`3.20×` vs v1）** | **`12,578 MiB` (`12.28G`)** |
| **`T=2048, B=4, GA=8, --ckpt-every-k 0` *（退火零重算）*** | **`32 / 32`** | **`80,063 tok/s`** | **`153.4 TFLOPS`** | **`+74.4%`（`2.86×` vs v1）** | **`12,578 MiB` (`12.28G`)** |

*（经 `compute-sanitizer --tool memcheck` 独立复验：`FP32 grad max |k1 - k2| = 3.73e-09`、`max |k1 - k0| = 3.73e-09`；前 3 步 Loss 逐位吻合 `10.5640 → 9.9538 → 9.6734`。按 `89.7K tok/s` 计算，单张共享 GPU 仅需约 19.8 小时即可吃满 Chinchilla 下限 `6.4B` tokens！）*

---

## 3. 精确一键复现命令与踩坑排查

### 3.1 复刻 Flint-125M 与 Flint-320M 预训练及退火（覆盖 8 GB / 16 GB / 24 GB 显卡）

```bash
# 1. 编译统一原生二进制
make -j$(nproc) ARCH=sm_120a flint   # 其他显卡直接执行 `make -j$(nproc) flint` 自动探测架构

# 2. 复现 Flint-125M（341M tok，显存 4,008 MiB）或 Flint-320M（零重算 89.7K tok/s @ 12.28 GiB 显存）
export FLINT_DATA_DIR=./data/corpus
MAX_STEPS=2400 ANNEAL_STEPS=200 MICRO_BATCH=16 GRAD_ACCUM=8 SEQ_LEN=1024 bash scripts/03_train_125m.sh

./build/flint train \
    --config configs/flint_320m.conf --config configs/vram_16g.conf \
    --train-data "$FLINT_DATA_DIR/tokenized/pretrain_320m_train.fbin" \
    --val-data "$FLINT_DATA_DIR/tokenized/en_val.fbin" \
    --val-data-zh "$FLINT_DATA_DIR/tokenized/zh_val.fbin" \
    --seq-len 1024 --micro-batch 8 --grad-accum 16 --auto-ckpt --milestone-interval 12000 --max-steps 1800 \
    --output-dir "$FLINT_DATA_DIR/runs/flint_320m/pretrain" \
    --tsv-log "$FLINT_DATA_DIR/runs/flint_320m/pretrain/train_log.tsv"

# 3. 长上下文 T=2048 高质量退火（从预训练 final.flint 初始化）
./build/flint train \
    --config configs/flint_320m.conf --config configs/vram_16g.conf --anneal-only \
    --init-from "$FLINT_DATA_DIR/runs/flint_320m/pretrain/final.flint" \
    --train-data "$FLINT_DATA_DIR/tokenized/anneal_hq.fbin" \
    --val-data "$FLINT_DATA_DIR/tokenized/en_val.fbin" \
    --val-data-zh "$FLINT_DATA_DIR/tokenized/zh_val.fbin" \
    --seq-len 2048 --micro-batch 8 --grad-accum 8 --max-steps 300 --lr 1e-4 \
    --output-dir "$FLINT_DATA_DIR/runs/flint_320m/anneal" \
    --tsv-log "$FLINT_DATA_DIR/runs/flint_320m/anneal/anneal_log.tsv"

# 4. 8 GB 消费级显卡（RTX 4060 / 3070 等）叠加 configs/vram_8g.conf（125M）或减小 --micro-batch
./build/flint train --config configs/flint_125m.conf --config configs/vram_8g.conf \
    --train-data "$FLINT_DATA_DIR/tokenized/pretrain_125m_train.fbin" \
    --val-data "$FLINT_DATA_DIR/tokenized/en_val.fbin" --output-dir runs/flint_125m_8g
```

### 3.2 常见踩坑与排查（Troubleshooting）

| 现象 / 报错 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| 启动报 `VRAM budget exceeded` | 配置的 `micro_batch_size × seq_len` 所需静态池超过 `max_vram_mb` | 调低 `--micro-batch`（如 `16 → 8 → 4`）并等比例调高 `--grad-accum`，保持全局单步 Token 数不变。 |
| 日志打印的 `MFU` 数值偏小（~14–15%） | `trainer.cu` 默认按桌面版满血 BF16 峰值（`750 TFLOPS`）且仅计 $6N$ 有效算力估算 | 通过环境变量 `FLINT_PEAK_TFLOPS` 设为本卡实际功耗墙下稠密峰值（如 Max-Q `325W`），并注意含重计算的实际硬件算力约为 $8N \cdot \text{tok/s}$。 |
| 共享生产机上吞吐出现短暂阶梯下跌 | 同卡线上服务拉高 SM 占用，触发 `NvmlGuard` 自动步间礼让 | 查看 `train_log.tsv` 的 `yield_ms` 列即可印证；个人独占卡可在配置中设 `enable_yield = false`。 |
| 训练中偶发梯度范数尖刺（125M `15.5` / 320M `18.1`） | 早期预热或个别高损 Micro-Batch 瞬态 | 设备端融合裁剪 `grad_clip = 1.0` 会自动截断保护；确认稳态范数回落到 `0.3–0.6` 且 `0 NaN` 即属完全健康。 |

---

**章节导航**：[← 第 04 章：高性能手写 Blackwell CUDA 算子](04-cuda-kernels.md) · [第 06 章：后训练对齐（ChatML SFT 与 DPO） →](06-sft-and-dpo.md)
