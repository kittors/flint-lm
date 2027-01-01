# 第 05 章 — 预训练引擎：混合精度、激活重计算与收敛实录

[**English**](../en/05-pretraining.md) | **简体中文** · [← 返回中文 README](../../README.zh-CN.md)

---

## 1. 设计动机与端到端预训练引擎

生产级预训练循环必须在绝不泄漏显存、绝不饿死 Tensor Core 的前提下同时解决四大系统问题：确定性静态显存规划、异步主机到设备数据流、无损 BF16/FP32 混合精度优化，以及逐比特精确断点续训。

**FlintLM** 将整套预训练引擎凝练在四个纯 C++20/CUDA 模块中（`src/model/memory_arena.{hpp,cu}`、`src/model/transformer.{hpp,cu}`、`src/train/dataloader.{hpp,cu}`、`src/train/trainer.cu`）——零 Python、零 PyTorch，且**训练步循环内部 0 次动态 `cudaMalloc`**。

```mermaid
flowchart LR
    FBIN[".fbin 语料分片 (mmap 零拷贝)"] --> DL["异步 Pinned DataLoader (双缓冲 + cudaEvent H2D)"]
    DL --> FWD["前向传播 (BF16 Tensor Core + 仅保留 L 层入口边界)"]
    FWD --> CE["融合分块交叉熵 (原地 BF16 dLogits 写回)"]
    CE --> BWD["反向传播 (单层激活重计算 -> FP32 参数梯度无损累加)"]
    BWD --> CLIP["设备端全局梯度裁剪 + 融合 AdamW (FP32 Master/m/v -> BF16)"]
    CLIP --> NVML["NvmlGuard 按 PID 礼让 + 结构化 TSV 遥测 + .fckpt 断点"]
```

### 核心子系统剖析
1. **静态显存规划器 `MemoryArena`（`src/model/memory_arena.{hpp,cu}`）**：启动时以 256 字节对齐预先精算全部权重、FP32 主权重、FP32 梯度、AdamW `m/v`、激活重计算边界、单层工作区与 cuBLASLt Scratchpad，送入 `NvmlGuard::check_allocation_allowed()` 校验通过后再执行一次连续分配；若配置超预算，在触碰 CUDA 显存**之前**即干净报错退出。
2. **双缓冲 Pinned Memory DataLoader（`src/train/dataloader.{hpp,cu}`）**：通过 `FbinReader`（`mmap`）零拷贝映射 `.fbin` 分片，后台预取微批次到锁页主机内存（`cudaHostAlloc`）并以 `cudaEvent` 异步衔接 H2D 传输，杜绝计算流空等磁盘或 PCIe。
3. **激活重计算与 FP32 无损累加（`src/model/transformer.cu`）**：前向仅保存 $L$ 个层入口张量（`B=4, T=2048` 下 Flint-125M 仅 `192 MiB`、Flint-320M 仅 `448 MiB`），反向逐层即时重算并将跨 `grad_accum_steps` 微步的参数梯度无损累加至 FP32 `dweight`。
4. **三段式学习率调度（`src/train/trainer.cu`）**：线性 Warmup → 余弦退火至中继水位（`max(min_lr, 0.25 * max_lr)`）→ 末期线性退火至 `min_lr`；并提供独立 `--anneal-only` 模式，支持高质量语料 + 上下文长度扩展退火（如 `T = 1024 → T = 2048` 切入 `anneal_hq.fbin`）。
5. **逐比特确定性续训（`.fckpt`）**：持久化 `step`、`tokens_seen`、`data_cursor`、`rng_seed` 与连续 FP32 主权重/`m`/`v`，`--resume latest.fckpt` 重载后最大 Logit 误差经 `test_engine` 实测为 **`0.000000`**。

---

## 2. 真机预训练与退火实测收敛曲线（`kzhy`, Blackwell `sm_120a`）

下图所有数据点均严格由 `kzhy`（**NVIDIA RTX PRO 6000 Blackwell**，`325W` Max-Q 功耗墙，CUDA `13.2.51`，`g++ 13.3`）产出的真实 `pretrain/train_log.tsv` 与 `anneal/anneal_log.tsv` 逐点绘制，全程 **0 NaN、0 Inf、0 OOM**。

<p align="center">
  <img src="../assets/pretrain_curves.svg" alt="图 6：Flint-125M 真实预训练与 T=2048 高质量退火全链路收敛曲线" width="100%"/>
</p>

### 2.1 Flint-125M 预训练与上下文扩展退火实录

- **阶段 1 — 上下文课程预训练（`T = 1024`, `B = 16`, `GA = 8`, `131,072 tok/step`）**：
  - 在 `pretrain_125m_train.fbin` 上完成 `2,400` 步优化器更新（**`314.57M` tokens**，`lr = 6e-4 → 6e-5`，`grad_clip = 1.0`）。
  - **实战热切加速案例（`step 400`）**：前 400 步运行在 FlashAttention-2 v1，稳态吞吐 `115.2–115.9K tok/s`；在 `step 400` 落盘 `latest.fckpt` 后，通过 `--resume` 无缝热切至 4-Warp 寄存器常驻 **FlashAttention-2 v2 (`sm_120a`)**，端到端吞吐瞬间跃升至 **`143.6K–145.8K tok/s`（+26.5%）**——对应 $6N$ 有效算力 **`107.3 TFLOPS`**、计入重计算 $8N$ 实际硬件算力 **`~143.1 TFLOPS`**（日志中 `MFU 14.3%` 是按满血桌面峰值 `750 TFLOPS` 作分母算出，在 `325W` Max-Q 功耗墙下实际能效极高）。
  - **共享生产卡安全实证**：全部 2,400 步进程总显存死锁在 **`4,008 MiB`（`3.91 GiB`）**（远低于 `15 GiB` 硬红线）；当同卡线上服务突发高负载（`other_sm_util = 50–71% [per-pid]`）时，`NvmlGuard` 精准礼让 5 次（累计仅 `1.2s`）后自动全速恢复。
- **阶段 2 — `T = 2048` 高质量退火（`B = 8`, `GA = 8`, `anneal_hq.fbin`）**：
  - 在 42% Cosmopedia + 43% Fineweb-Edu-Zh 4–5 分 + 15% 代码高质量集上运行 `200` 步线性退火（**`26.21M` tokens**，`lr = 1.2e-4 → 1.06e-5`）。
  - `T = 2048` 稳态吞吐达 **`113.3K tok/s`**（相对旧版 FA-2 v1 的 `67.3K` 实测提速 **`1.68×`**），显存维持 **`4,008 MiB`**，将留出困惑度进一步压低至 **`en_val = 87.41`** 与 **`zh_val = 42.57`**。

| 关键步数 | 累计 Token | 阶段与序列长度 | Train Loss | `en_val` Loss / PPL (C4) | `zh_val` Loss / PPL | 实测吞吐 (`tok/s`) | 进程显存 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `step 1` | `0.13M` | 预训练 (`T=1024`, FA-2 v1) | `10.5611` | `10.4730` / `35,349` | `10.5097` / `36,670` | `100.7K` | `4,008 MiB` |
| `step 200` | `26.21M` | 预训练 (`T=1024`, FA-2 v1) | `5.4822` | `6.3075` / `548.68` | `6.7090` / `819.72` | `115.5K` | `4,008 MiB` |
| `step 400` | `52.43M` | 断点热切 → **FA-2 v2** | `4.8158` | `5.7402` / `311.13` | `5.8690` / `353.90` | `115.2K → 145.8K` | `4,008 MiB` |
| `step 1200` | `157.29M` | 预训练 (`T=1024`, FA-2 v2) | `3.3156` | `4.7703` / `117.95` | — | `143.7K` | `4,008 MiB` |
| `step 2400` | `314.57M` | 预训练结束 (`T=1024`) | `3.0058` | `4.5113` / `91.04` | `3.8192` / `45.57` | `143.6K` | `4,008 MiB` |
| **`anneal 200`** | **`340.79M`** | **高质量退火 (`T=2048`)** | **`2.95–3.41`** | **`4.4706` / `87.41`** | **`3.7511` / `42.57`** | **`113.3K` (`1.68×`)** | **`4,008 MiB`** |

### 2.2 Flint-320M 主力旗舰实时遥测（Loop 2 正在 `kzhy` 推进）

32 层深窄主力版 **Flint-320M**（`319.35M` 参数）已在 `kzhy` 上基于 `3.943B` `pretrain_320m_train.fbin` 与 `512.34M` `anneal_hq.fbin` 启动实训：
- **静态 `MemoryArena`**：`7,457.95 MiB`，进程总 VRAM 死锁 **`8,076 MiB`（`7.89 GiB`）**——距 `14 GiB` 目标水位保留超过 **`6.1 GiB`** 充裕安全垫。
- **实测吞吐**：**`58.8K tok/s`**（相对旧版 FA-2 v1 的 `28.0K` 提速 **`2.10×`**），折合 $6N$ 有效算力 **`112.7 TFLOPS`** / 计入重计算 $8N$ 实际硬件算力 **`~150.2 TFLOPS`**（`325W` Max-Q 功耗墙）。
- *待 Flint-320M Loop 2 全部完成后，其完整收敛曲线与留出 PPL 将直接叠加回填至 Figure 6 与本表。*

---

## 3. 一键复现命令与踩坑排查

### 3.1 复现 Flint-125M 预训练与退火（兼容 8 GB / 16 GB / 24 GB 显卡）

```bash
# 1. 编译原生可执行文件
make -j$(nproc) ARCH=sm_120a flint   # 其他显卡直接执行 `make -j$(nproc) flint` 自动探测架构

# 2. 一键运行 Flint-125M 预训练 + T=2048 退火（默认叠加 16 GB / <=14 GiB 安全档）
export FLINT_DATA_DIR=./data/corpus
MAX_STEPS=2400 ANNEAL_STEPS=200 MICRO_BATCH=16 GRAD_ACCUM=8 SEQ_LEN=1024 \
    bash scripts/03_train_125m.sh

# 3. 断点续训直接调用（支持热切新版算子二进制）
./build/flint train \
    --config configs/flint_125m.conf --config configs/vram_16g.conf \
    --train-data "$FLINT_DATA_DIR/tokenized/pretrain_125m_train.fbin" \
    --val-data "$FLINT_DATA_DIR/tokenized/en_val.fbin" \
    --val-data-zh "$FLINT_DATA_DIR/tokenized/zh_val.fbin" \
    --resume "$FLINT_DATA_DIR/runs/flint_125m/pretrain/latest.fckpt" \
    --output-dir "$FLINT_DATA_DIR/runs/flint_125m/pretrain" \
    --tsv-log "$FLINT_DATA_DIR/runs/flint_125m/pretrain/train_log.tsv"

# 4. 在 8 GB 消费级显卡（RTX 4060 / 3070）上叠加 configs/vram_8g.conf：
./build/flint train --config configs/flint_125m.conf --config configs/vram_8g.conf \
    --train-data "$FLINT_DATA_DIR/tokenized/pretrain_125m_train.fbin" \
    --val-data "$FLINT_DATA_DIR/tokenized/en_val.fbin" \
    --output-dir runs/flint_125m_8g
```

### 3.2 常见踩坑与排查（Troubleshooting）

| 现象 / 报错信息 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| 启动即报 `VRAM budget exceeded` | 当前 `micro_batch_size × seq_len` 静态规划超过 `max_vram_mb` | 调小 `--micro-batch`（如 `16 → 8 → 4`）并同比放大 `--grad-accum`，保持每步全局 Token 数不变。 |
| 日志中的 `MFU` 百分比看起来偏低（~14–15%） | `trainer.cu` 用桌面满血峰值 `750 TFLOPS` 作分母且仅计入 $6N$ 未计重计算 | 可设 `FLINT_PEAK_TFLOPS` 为本卡真实持续功耗墙峰值，并结合 $8N \cdot \text{tok/s}$ 评估实际硬件算力。 |
| 共享主机上偶发单步吞吐骤降 | 同卡线上服务突发高利用率触发了 `NvmlGuard` 自动礼让 | 检查 `train_log.tsv` 中 `yield_ms` 列；在独占单租户显卡上可通过 `enable_yield = false` 关闭礼让。 |
| 第 20 步左右出现 `grad_norm ~ 15.5` 尖刺 | Warmup 初期词嵌入与投影层梯度幅值的正常瞬态 | 由 `adamw_step_fused` 内部设备端 `grad_clip = 1.0` 自动截断护航，观察稳态范数回落至 `0.3–0.8` 即可。 |

---

**章节导航**：[← 第 04 章：Blackwell 与多代架构手写 CUDA 算子](04-cuda-kernels.md) · [第 06 章：后训练对齐（ChatML 多轮 SFT 与 DPO） →](06-sft-and-dpo.md)
