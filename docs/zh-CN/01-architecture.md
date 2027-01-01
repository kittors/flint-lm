# 第 01 章 — 架构设计、二进制契约与 15 GiB 静态显存工程

[**English**](../en/01-architecture.md) | **简体中文** · [← 返回中文 README](../../README.zh-CN.md)

---

## 1. 设计动机与核心权衡

主流大模型工程栈往往将底层 GPU 执行隐藏在层层 Python 解释器、动态显存缓存池与深度学习框架调度器之后。**FlintLM** 选择了完全透明的硬核路线：从原始语料清洗、Byte-Level BPE 分词训练、手写 CUDA 内核、BF16 混合精度预训练、ChatML SFT / DPO 对齐，到 INT8 / W4A16 权重量化与纯 C++ `epoll` SSE 流式推理服务，全部 7 个阶段均由**单一零 Python 依赖的原生 C++20/CUDA 可执行文件（`flint`）**完成。

<p align="center">
  <img src="../assets/lifecycle_overview.svg" alt="FlintLM 7 阶段全生命周期总览图" width="100%"/>
</p>

`include/flint/` 下的每一条契约，都围绕以下四个关键工程权衡展开：

| 决策维度 | FlintLM 的选择 | 放弃的备选方案 | 工程依据 |
| :--- | :--- | :--- | :--- |
| **深窄 vs 浅宽** | **深窄结构**（320M 采用 `32L × 896d`，宽高比 `28`） | 浅宽结构（如 `12L × 1280d`） | MobileLLM 与 SmolLM2 等小模型缩放律实证表明，在 100M–500M 参数量级下，增加网络深度可显著提升多步推理能力与单位参数困惑度收益，同时缩小单层激活宽度。 |
| **注意力训练稳定性** | **Pre-RMSNorm + Per-Head QK-Norm + NeoX RoPE** | Post-LayerNorm / 无 QK-Norm | 在 RoPE 旋转前对每个 `64` 维的 Q/K 注意力头独立执行 RMSNorm，可有效抑制 BF16 下高学习率（`4e-4`–`6e-4`）导致的 Attention Logit 爆炸与 Loss 尖刺。 |
| **KV Cache 压缩** | **GQA（`n_kv_heads = 2`，125M 为 6:1，320M 为 7:1）** | 传统 MHA（`12` 或 `14` 个 KV 头） | 将推理 KV Cache 显存与单 Token 访存带宽压缩 **6×–7×**（320M 在 2K 上下文仅占 `32 MiB`），直接释放 Decode 阶段吞吐并大幅提升 Paged KV 并发批大小。 |
| **显存确定性** | **预分配连续 `MemoryArena` + 硬限 ≤ 15 GiB NVML 守卫** | 按需动态 `cudaMalloc` 增长 | 消除显存碎片化，在启动第一步前即从数学上杜绝 OOM 越界——既确保共享生产卡上零干扰，又让 8–16 GB 消费级显卡直接复刻训练。 |

---

## 2. 数学形式化推导与精确参数核算

<p align="center">
  <img src="../assets/model_architecture.svg" alt="FlintLM 深窄现代 Transformer 架构解剖图" width="100%"/>
</p>

### 2.1 前向传播数学公式

给定输入 Token ID 序列 $t = (t_1, \dots, t_T) \in \{0, \dots, V-1\}^T$（其中词表大小 $V = 32{,}768$）：

1. **共享词表嵌入（Tied Token Embedding）**（$W_{\text{emb}} \in \mathbb{R}^{V \times D}$，BF16 存储）：
   $$x^{(0)}_i = W_{\text{emb}}[t_i] \in \mathbb{R}^D$$

2. **RMSNorm**（内部方差规约使用 FP32 累加，$\varepsilon = 10^{-5}$）：
   $$\operatorname{RMSNorm}(x; \gamma) = \frac{x}{\sqrt{\frac{1}{D}\sum_{j=1}^{D} x_j^2 + \varepsilon}} \odot \gamma$$

3. **带 Per-Head QK-Norm 与 NeoX RoPE 的分组查询注意力（GQA）**：
   对第 $\ell \in \{0, \dots, L-1\}$ 层，先做 Pre-RMSNorm 得 $h = \operatorname{RMSNorm}(x^{(\ell)}; \gamma_{\text{attn}}^{(\ell)})$：
   $$Q = h W_Q^\top \in \mathbb{R}^{T \times H_q \times d_h}, \qquad K = h W_K^\top \in \mathbb{R}^{T \times H_{kv} \times d_h}, \qquad V = h W_V^\top \in \mathbb{R}^{T \times H_{kv} \times d_h}$$
   其中单头维度 $d_h = 64$，$H_{kv} = 2$，$H_q \in \{12, 14\}$。随后使用每层共享的 $q_{\text{norm}}, k_{\text{norm}} \in \mathbb{R}^{d_h}$ 对每个注意力头独立施加 **Per-Head QK-Norm**：
   $$\hat{Q}_{t,m} = \operatorname{RMSNorm}(Q_{t,m}; q_{\text{norm}}), \qquad \hat{K}_{t,g} = \operatorname{RMSNorm}(K_{t,g}; k_{\text{norm}})$$
   接着执行 **NeoX Half-Split RoPE**（`rotate_half`，基频 $\theta = 10{,}000.0$），将每个头的前后两半 $(u_1, u_2) \in \mathbb{R}^{d_h/2} \times \mathbb{R}^{d_h/2}$ 按位置 $p$ 旋转：
   $$\operatorname{RoPE}(u, p) = \begin{bmatrix} u_1 \odot \cos(p \omega) - u_2 \odot \sin(p \omega) \\ u_2 \odot \cos(p \omega) + u_1 \odot \sin(p \omega) \end{bmatrix}, \qquad \omega_k = \theta^{-2k / d_h}$$
   最后在片上 SRAM 中以 $O(N)$ 显存执行因果 **FlashAttention-2**（第 $m$ 个 Query 头共享第 $g = \lfloor m / (H_q / H_{kv}) \rfloor$ 个 KV 头）：
   $$a^{(\ell)} = \operatorname{FlashAttn2}_{\text{causal}}(\operatorname{RoPE}(\hat{Q}), \operatorname{RoPE}(\hat{K}), V) W_O^\top, \qquad u^{(\ell)} = x^{(\ell)} + a^{(\ell)}$$

4. **SwiGLU 前馈子层**（$d_{\text{ff}} \in \{2048, 2688\}$）：
   $$z = \operatorname{RMSNorm}(u^{(\ell)}; \gamma_{\text{ffn}}^{(\ell)})$$
   $$x^{(\ell+1)} = u^{(\ell)} + \Big(\operatorname{SiLU}(z W_{\text{gate}}^\top) \odot (z W_{\text{up}}^\top)\Big) W_{\text{down}}^\top, \qquad \operatorname{SiLU}(s) = \frac{s}{1 + e^{-s}}$$

5. **末层归一化、权重共享输出头与融合分块交叉熵**：
   $$\hat{y} = \operatorname{RMSNorm}(x^{(L)}; \gamma_{\text{final}}), \qquad \text{logits} = \hat{y} W_{\text{emb}}^\top \in \mathbb{R}^{T \times V}$$
   训练与对齐阶段由 `fused_cross_entropy_fwd_bwd` 通过在线 LogSumExp 原地写回梯度（免实例化 FP32 巨型 `[B, T, V]` 缓冲），并原生支持 `target == -100`（`special_tokens::IGNORE_INDEX`）用于 SFT 的 Assistant-only Loss Mask。

### 2.2 精确到个位的参数量核算

[`include/flint/config.hpp`](../../include/flint/config.hpp) 中的 `ModelConfig::estimate_params()` 精确定义了模型参数总量公式：

```cpp
u64 estimate_params() const noexcept {
    const u64 embed = static_cast<u64>(vocab_size) * d_model;
    const u64 q_w   = static_cast<u64>(q_dim()) * d_model;
    const u64 k_w   = static_cast<u64>(kv_dim()) * d_model;
    const u64 v_w   = static_cast<u64>(kv_dim()) * d_model;
    const u64 o_w   = static_cast<u64>(d_model) * q_dim();
    const u64 ffn_w = 3ULL * static_cast<u64>(d_ff) * d_model;
    const u64 norms = 2ULL * d_model + (use_qk_norm ? 2ULL * head_dim : 0ULL);
    const u64 per_layer = q_w + k_w + v_w + o_w + ffn_w + norms;
    const u64 lm_head = tie_embeddings ? 0ULL : embed;
    return embed + static_cast<u64>(n_layers) * per_layer + d_model + lm_head;
}
```

| 参数模块 | 解析公式 | Flint-125M 精确参数量 | Flint-320M 精确参数量 |
| :--- | :--- | ---: | ---: |
| 共享词嵌入（`embed.weight`） | $V \times D$ | `25,165,824` | `29,360,128` |
| 单层注意力线性投影（$W_Q, W_K, W_V, W_O$） | $2D^2 + 2D(H_{kv}d_h)$ | `1,376,256` | `1,835,008` |
| 单层 SwiGLU 投影（$W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$） | $3 \times D \times d_{\text{ff}}$ | `4,718,592` | `7,225,344` |
| 单层归一化（`attn_norm`、`ffn_norm`、`q_norm`、`k_norm`） | $2D + 2d_h$ | `1,664` | `1,920` |
| 单层 Transformer Block 小计 | $\text{Attn} + \text{FFN} + \text{Norms}$ | `6,096,512` | `9,062,272` |
| 全部 $L$ 层主干参数 | $L \times \text{Block}$ | `97,544,192` | `289,992,704` |
| 末层 RMSNorm（`final_norm.weight`） | $D$ | `768` | `896` |
| **精确总参数量（LM Head 权重共享占 0 额外参数）** | — | **`122,710,784` (`122.71M`)** | **`319,353,728` (`319.35M`)** |

### 2.3 全链路张量与混合精度数据流

```mermaid
flowchart LR
    A["输入 Token IDs (uint16 [B, T])"] --> B["词嵌入查表 (BF16 [B, T, D])"]
    B --> C["Block x N: Pre-RMSNorm + GQA + QK-Norm + RoPE + FA-2"]
    C --> D["Block x N: 融合残差加 + Pre-RMSNorm + SwiGLU"]
    D --> E["Final RMSNorm + 共享 LM Head (BF16)"]
    E --> F["融合分块 Cross-Entropy (FP32 LSE, ignore_index=-100)"]
    F --> G["反向传播: BF16 激活梯度 / FP32 参数梯度无损累加"]
    G --> H["Fused AdamW (FP32 Master + m, v -> 回写 BF16 权重)"]
```

---

## 3. 四大零拷贝二进制协议解剖（`include/flint/format.hpp`）

脱离 Python pickle、Safetensors 与 Protobuf 后，FlintLM 全部跨阶段产物采用紧凑的小端二进制结构体，并由编译期 `static_assert` 严格锁定字节尺寸。

### 3.1 不可变特殊 Token ID 契约（`include/flint/types.hpp`）

前 8 个 Token ID 在数据清洗、BPE 训练、SFT ChatML 遮罩、DPO 对齐与推理服务之间永久固定：

| ID | 标准文本表示 | 常量名 | 职责说明 |
| :-: | :--- | :--- | :--- |
| `0` | `<\|endoftext\|>` | `special_tokens::EOT` | 预训练 `.fbin` 文档边界分隔符与推理停止符 |
| `1` | `<\|pad\|>` | `special_tokens::PAD` | 序列填充符 |
| `2` | `<\|im_start\|>` | `special_tokens::IM_START` | ChatML 单轮对话起始标记 |
| `3` | `<\|im_end\|>` | `special_tokens::IM_END` | ChatML 单轮对话结束标记（计入 SFT 助手 Loss） |
| `4` | `<\|system\|>` | `special_tokens::SYSTEM` | ChatML 系统角色头 |
| `5` | `<\|user\|>` | `special_tokens::USER` | ChatML 用户角色头 |
| `6` | `<\|assistant\|>` | `special_tokens::ASSISTANT` | ChatML 助手角色头（触发后续 Token Loss 解罩） |
| `7` | `<\|reserved_7\|>` | `special_tokens::RESERVED_7` | 预留扩展位（工具调用 / 思维链预留） |

> **ChatML 多轮拼接契约**：`<|im_start|><|role|>content<|im_end|>\n` —— 所有非助手区间的标签置为 `-100`（`special_tokens::IGNORE_INDEX`）。

### 3.2 `.fbin` 预训练 Token 分片格式（64 字节固定头）

专为异步 Pinned Memory DataLoader 直接 `mmap()` 顺序流式读取设计：

| 字节偏移 | 长度 | 字段名 | 类型 | 协议约定 |
| :---: | :---: | :--- | :---: | :--- |
| `0..7` | `8 B` | `magic` | `char[8]` | `"FLNTBIN1"` |
| `8..11` | `4 B` | `version` | `u32` | `1` |
| `12..15` | `4 B` | `vocab_size` | `u32` | `32768` |
| `16..23` | `8 B` | `num_tokens` | `u64` | 紧随头部的 `uint16_t` Token 总数 |
| `24..27` | `4 B` | `dtype` | `u32` | `1`（`FBIN_DTYPE_UINT16`） |
| `28..31` | `4 B` | `flags` | `u32` | 位掩码（`DOC_BOUNDARIES = 1<<0`、`SFT_PACKED = 1<<1`） |
| `32..63` | `32 B` | `reserved` | `u8[32]` | 全零填充（`sizeof(FbinHeader) == 64`） |
| `64..EOF` | `2 * num_tokens` | `tokens[]` | `u16[]` | 连续原始 Token ID 流 |

### 3.3 `.ftok` Byte-Level BPE 分词器格式

由 4 段紧密衔接的数据区构成（`FtokHeader = 64 B`、`FtokMergeRule = 16 B`、`FtokVocabEntry = 8 B`）：

1. **`FtokHeader`（64 B）**：`magic="FLNTTOK1"`、`version=1`、`vocab_size=32768`、`num_merges`、`num_special=8`、`flags`（`FTOK_FLAG_BYTE_LEVEL=1`）、`vocab_table_bytes`、`reserved[32]`。
2. **`FtokMergeRule[num_merges]`（每项 16 B）**：`{left_id, right_id, merged_id, rank}`，按合并优先级 `rank` 升序排列（`0 .. num_merges-1`）。
3. **`FtokVocabEntry[vocab_size]`（每项 8 B）**：`{offset, length, flags}`（标识 `NORMAL` / `SPECIAL` / `RAW_BYTE`）。
4. **原始字节词池（`vocab_table_bytes`）**：保存每个词条的原始字节序列，供零拷贝 O(1) 查表解码。

### 3.4 `.flint` 统一零拷贝权重格式（256 字节对齐）

单文件结构同时承载 **BF16**、**INT8 Per-Channel** 与 **W4A16 Group-Wise** 推理权重，所有张量数据区均满足 `256 B` 对齐以便直接 `mmap()` 映射及对齐向量化 DMA 传输：

- **`FlintHeader`（128 B）**：`magic="FLINTW01"`、`version=1`、`weight_dtype`（`BF16=1`、`INT8=3`、`W4A16=4`）、`quant_group_size`（`0` 或 `128`）、`num_tensors`、完整模型超参（`vocab_size..rms_norm_eps`、`arch_flags`）、256B 对齐的 `data_offset` 与 `total_file_bytes`。
- **`FlintTensorEntry[num_tensors]`（每项 128 B）**：`name[64]`、`dtype`、`ndim`、行优先 `shape[4]`（线性层 `[out, in]`）、相对 `data_offset` 的 256B 对齐 `byte_offset`、`byte_size`、`quant_group_size`。
- **规范张量命名与量化打包布局**：
  - 词嵌入与归一化层（恒为 BF16）：`embed.weight`、`layers.{i}.attn_norm.weight`、`layers.{i}.attn.q_norm.weight`、`layers.{i}.attn.k_norm.weight`、`layers.{i}.ffn_norm.weight`、`final_norm.weight`。
  - 线性层（`attn.{wq,wk,wv,wo}`、`ffn.{w_gate,w_up,w_down}`）：
    - **BF16**：`<prefix>.weight`（`bf16[N, K]`）。
    - **INT8 Per-Channel**：`<prefix>.weight`（`int8[N, K]`）+ `<prefix>.scale`（`fp32[N]`）。
    - **W4A16 Group-128**：`<prefix>.weight`（`uint32[N, K/8]`，每个 `uint32` 紧凑打包 8 个 `uint4`）+ `<prefix>.scale`（`bf16[N, K/128]`）+ 可选 `<prefix>.zero`（省略时默认对称零点 `zero = 8`）。

### 3.5 `.fckpt` 断点续训检查点（256 字节头）

记录确定性续训状态（`step`、`tokens_seen`、`data_cursor`、`rng_seed`、`best_val_loss`、`last_train_loss`），后接 256B 对齐的连续 **FP32 主权重**、**AdamW 一阶矩 `m`** 与 **二阶矩 `v`**，保证训练中断后逐比特精确接续。

---

## 4. 15 GiB 静态显存工程与多显卡复刻档位

<p align="center">
  <img src="../assets/vram_layout_15gb.svg" alt="15 GiB 静态显存布局与多显卡复刻档位图" width="100%"/>
</p>

### 4.1 预训练理论显存预算剖析（`configs/vram_16g.conf`，`B = 4`, `T = 2048`）

FlintLM 通过 `VramAllocationBreakdown`（`include/flint/tensor.hpp`）对每一类显存分项记账。在 **BF16 计算权重 + FP32 主权重/梯度/AdamW 优化器状态** 方案下，静态训练状态精确占用 **$2 + 4 + 4 + 8 = 18\text{ 字节/参数}$**：

| 显存分区 | 解析计算公式 | Flint-125M (`122.71M`) | Flint-320M (`319.35M`) |
| :--- | :--- | :---: | :---: |
| BF16 计算权重 | $2N$ | `0.23 GiB` (`234 MiB`) | `0.59 GiB` (`609 MiB`) |
| FP32 主权重（Master） | $4N$ | `0.46 GiB` (`468 MiB`) | `1.19 GiB` (`1,218 MiB`) |
| FP32 AdamW 一阶/二阶矩（`m, v`） | $8N$ | `0.91 GiB` (`936 MiB`) | `2.38 GiB` (`2,436 MiB`) |
| FP32 无损累加梯度（`Grads`） | $4N$ | `0.46 GiB` (`468 MiB`) | `1.19 GiB` (`1,218 MiB`) |
| **静态状态小计** | **$18N$** | **`2.06 GiB`** | **`5.35 GiB`** |
| 激活重计算层边界（保留 $L$ 层输入） | $L \cdot B \cdot T \cdot D \cdot 2\text{ B}$ | `0.19 GiB` (`192 MiB`) | `0.44 GiB` (`448 MiB`) |
| 单层前反向重算工作区 + FA-2 + 分块 CE | 瞬时峰值 | `~1.46 GiB` | `~2.01 GiB` |
| cuBLASLt Scratchpad + CUDA Runtime 上下文 | 固定底座 | `~0.95 GiB` | `~1.10 GiB` |
| **理论解析总峰值（目标安全线 `14.0 GiB`）** | — | **`~4.66 GiB`** | **`~8.90 GiB`** |

> **为什么必须融合分块 Cross-Entropy？** 若朴素分配 `[B=4, T=2048, V=32768]` 的 FP32 Logits 与 FP32 梯度，仅最后一层输出头就会瞬间吞掉 $2 \times 8192 \times 32768 \times 4\text{ B} = \mathbf{2.0\text{ GiB}}$（`B=8` 时高达 `4.0 GiB`）。通过分块在线 Softmax 原地覆写 BF16 梯度（`dlogits == logits`），彻底抹平显存尖峰。

> **为什么开启激活重计算（Activation Checkpointing）？** 32 层深窄网络若完整缓存全部 Attention 与 SwiGLU 中间激活，单激活项即可突破 `14 GiB`；仅保存每层入口张量（仅 `448 MiB`）并在反向阶段逐层即时重算，以约 25% 额外算力换取 **> 6× 的激活显存压缩**。

### 4.2 推理 Paged KV Cache 精确体积

[`include/flint/model.hpp`](../../include/flint/model.hpp) 中 `PagedKVCacheSpec` 采用 `[num_blocks, n_kv_heads, block_size=16, head_dim=64]` 的 BF16 分页布局：

$$\text{单 Token 显存} = L \times 2_{\text{K,V}} \times H_{kv} \times d_h \times 2\text{ B}$$

- **Flint-125M**：$16 \times 2 \times 2 \times 64 \times 2 = \mathbf{8\text{ KiB/token}}$（2K 序列仅占 `16.00 MiB`；默认 `1024 blocks = 16,384` 槽位仅占 `128.00 MiB`）。
- **Flint-320M**：$32 \times 2 \times 2 \times 64 \times 2 = \mathbf{16\text{ KiB/token}}$（2K 序列仅占 `32.00 MiB`；默认 `1024 blocks = 16,384` 槽位仅占 `256.00 MiB`）。

---

## 5. 生产共租安全：`NvmlGuard` 源码深度剖析

在共享生产卡（如同时承载线上 Qwen4/OCR 服务的 96 GB Blackwell 工作站）上开展大模型训练，不能靠“口头自律”，必须靠代码级硬闸门兜底。[`src/common/nvml_guard.cpp`](../../src/common/nvml_guard.cpp) 构筑了三道防线：

### 5.1 零硬链接依赖的动态 NVML 加载
不强制链接 `-lnvidia-ml`（避免在 macOS 或无卡 CPU 容器上编不过），而是通过 `dlopen("libnvidia-ml.so.1")` + `dlsym()` 按需解析符号；无驱动环境下自动平滑降级为 CPU 模式，不影响配置校验、数据清洗与 BPE 分词工具运行。

### 5.2 初始化强制 15 GiB 钳位与防绕过锁定
[`include/flint/types.hpp`](../../include/flint/types.hpp) 固化 `HARD_VRAM_LIMIT_MB = 15360`（15 GiB）与 `DEFAULT_VRAM_BUDGET_MB = 14336`（14 GiB）。除非在独占单租户主机上显式导出 `FLINT_ALLOW_HIGH_VRAM=1`，`NvmlGuard::init()` 会同时**强制锁定 `cfg_.enforce_hard_cap = true`**（堵死在配置里写 `enforce_hard_cap = false` 绕过拦截的可能）并**将任何高于 15 GiB 的 `max_vram_mb` 强制钳位回 `15,360 MiB`**：

```cpp
if (!allow_high_vram_override()) {
    if (!cfg_.enforce_hard_cap) {
        cfg_.enforce_hard_cap = true; // 共享主机禁止关闭硬限闸门
    }
    if (target_mb > HARD_VRAM_LIMIT_MB) {
        target_mb = HARD_VRAM_LIMIT_MB; // 强制钳位至 15,360 MiB (15 GiB)
    }
}
```

### 5.3 分配前三重闸门与步间分级礼让状态机

每次 `MemoryArena` 发起显存申请前，必须先通过 `check_allocation_allowed(requested_bytes, current_allocated_bytes)` 的三重联检：
1. 静态池预测总量 ≤ `effective_max_vram_bytes_`（默认 ≤ 14–15 GiB）；
2. NVML 实报 `self_vram_bytes + requested_bytes` ≤ `effective_max_vram_bytes_`；
3. 宿主机剩余显存 `free_vram_bytes` ≥ `requested_bytes + min_system_free_bytes_`（默认至少为邻近线上服务留出 `4,096 MiB` 缓冲）。

此外，训练主循环每完成一个优化器步，都会调用 `yield_if_needed()` 通过 `nvmlDeviceGetProcessUtilization`（commit `bd6b4e0`）按 PID 精确拆分 `self_sm_util_pct` 与 `other_sm_util_pct`（仅当驱动不支持进程级采样时回退整卡 `gpu_util_pct`）。这一升级源于 `kzhy` 首轮实训中抓出的真实工程暗坑：训练刚结束一步立刻读整卡 `gpu_util_pct` 会把自己刚跑完的 100% 算力误判为线上流量，白白休眠 `600 ms` 损耗约 25% 吞吐；按 PID 剥离后，线上闲时全速狂飙，一旦 `other_sm_util_pct >= yield_other_util_pct` 或 `free_vram < min_system_free_mb` 则立即分级礼让：

```mermaid
flowchart TD
    S["优化器步结束: 调用 yield_if_needed()"] --> Q["查询 NVML 进程级快照 (other_sm_util_pct, free_vram)"]
    Q --> C1{"剩余显存 free_vram < min_system_free_mb?"}
    C1 -- "是 (低余量警报)" --> Y1["休眠 min(max_yield, max(4x base, 1000ms))"]
    C1 -- "否" --> C2{"other_procs > 0 且 other_sm_util >= 85%?"}
    C2 -- "是 (高竞争)" --> Y2["休眠 min(max_yield, 3x base)"]
    C2 -- "否" --> C3{"other_procs > 0 且 other_sm_util >= 70%?"}
    C3 -- "是 (中竞争)" --> Y3["休眠 min(max_yield, 2x base)"]
    C3 -- "否" --> C4{"other_procs > 0 且 other_sm_util >= yield_other_util_pct?"}
    C4 -- "是 (轻竞争)" --> Y4["休眠基础时长 yield_sleep_ms (200ms)"]
    C4 -- "否 (邻近进程空闲)" --> N["返回 0ms — 零停顿全速继续"]
```

---

## 6. 多架构构建系统与统一 CUDA 算子契约

### 6.1 多架构自适应 `Makefile`

[`Makefile`](../../Makefile) 默认开启严格编译告警（`-std=c++20 -O3 -Wall -Wextra -Wpedantic`）并自动适配主流 NVIDIA 显卡代际：
- **自动探测**：通过 `nvidia-smi --query-gpu=compute_cap` 自动设置 `ARCH=sm_XX`（无卡环境回退至 `sm_80`）。
- **Blackwell 特性覆盖**：执行 `make ARCH=sm_120a` 生成 `-gencode arch=compute_120a,code=sm_120a`，解锁 Blackwell 架构专属特性。
- **跨代胖二进制**：执行 `make ARCH_ALL=1` 同时打包 `sm_80 / sm_86 / sm_89 / sm_90 / sm_120` 与 `compute_120` PTX。
- **纯 CPU 构建**：执行 `make CPU_ONLY=1` 自动跳过 `nvcc`，在 Linux 或 macOS 上一键编译配置、清洗与分词模块。

### 6.2 全局 CUDA 算子契约（`include/flint/kernels.hpp`）

`namespace flint::kernels` 下全部前反向与推理内核共同遵守五条硬契约：
1. **统一 BSHD 张量布局**：Attention、QK-Norm、RoPE 均以 `[B, T, n_heads, head_dim]` 原地操作，与线性层 GEMM 无缝衔接，零转置拷贝。
2. **统一行优先权重布局**：所有线性层权重存储为 `[out_features, in_features]`（即 `Y = X @ W^T`）。
3. **零隐式分配与同步**：算子入口严禁内部 `cudaMalloc` 或 `cudaDeviceSynchronize`，所有临时工作区均由外部静态池传入且支持异步 `cudaStream_t`。
4. **原生 CUDA Graph 兼容**：单 Token Decode 算子（`rope_forward`、`paged_kv_cache_append`、`flash_decoding_paged`）全部通过**设备端指针**读取位置索引、序列长度与页表，一次 Graph 捕获即可跨任意生成长度零重构重放。
5. **FP32 参数梯度无损累加**：`embedding_backward`、`rmsnorm_backward` 与 `gemm_bf16_fp32_out` 直接向 FP32 梯度缓冲区累加，确保 16–32 步梯度累积与共享 Embedding/LM-Head 梯度零精度损失。

---

## 7. 一键复现命令、预期输出与踩坑排查

### 7.1 精确复现步骤（Milestone 0）

```bash
# 1. 检查自动探测到的编译器与 GPU SM 架构
make info

# 2. 编译统一命令行二进制 `./build/flint`
make -j$(nproc)
# （在 RTX PRO 6000 Blackwell / B200 上可使用：make ARCH=sm_120a -j$(nproc)）

# 3. 执行 Milestone 0 全套自动化契约与显存红线校验
make test-m0
```

### 7.2 预期输出参考

执行 `make test-m0` 会依次校验 `version` 结构体大小、4 组模型与显存档位叠加配置，并验证 `NvmlGuard` 成功拦截超 15 GiB 申请同时放行合法的 `12,288 MiB` 模拟分配：

```text
FlintLM 0.1.0-m0 | arch=sm_120 | CUDA_TYPES=1
Binary Contracts: FbinHeader=64B, FtokHeader=64B, FlintHeader=128B, FlintTensorEntry=128B, FckptHeader=256B
Special Tokens (8): 0=<|endoftext|> 1=<|pad|> 2=<|im_start|> 3=<|im_end|> 4=<|system|> 5=<|user|> 6=<|assistant|> 7=<|reserved_7|>
Safety Ceiling: default_budget=14336 MiB, hard_cap=15360 MiB (15 GiB)

[OK] Config validated (2 file(s))
Model: flint-320m (319.354M params, L=32, D=896, H=14, KV=2, Hd=64, FF=2688, V=32768, Seq=2048, QK-Norm=on, Tied=on)
Train: micro_bs=4, grad_accum=32, seq_len=2048, tokens/step=262144, ckpt=on, bf16=on
Guard: device=0, max_vram_mb=14336 (hard_cap<=15360 MiB default), min_free_mb=4096, yield=on (util>=50%)
Paged KV Cache (1024 blocks x 16 tok): 256.00 MiB (16.00 KiB/tok)

[PASS] Over-cap allocation rejected: VRAM budget exceeded: requested=15360 MiB ... > cap=14336 MiB
[ALLOW] Simulated allocation (12288 MiB): within budget & headroom
[PASS] Self VRAM within budget.
```

*（在无 GPU 的机器上使用 `make CPU_ONLY=1` 编译运行时，`check-gpu` 会输出 `GPU[NVML unavailable: CPU-only or driver not loaded]`，但静态 15 GiB 越界拦截逻辑仍会完整执行并通过。）*

> **Milestone 0 真机实测记录（`kzhy`，commit `dfa0da1`）**：使用 `g++ 13.3` + `nvcc 13.2.51` 在自动探测 `sm_120`、`ARCH=sm_120a` 及 `ARCH_ALL=1` 下全部 **0 errors / 0 warnings** 编译通过；`./build/flint check-gpu` 实测识别 `NVIDIA RTX PRO 6000 Blackwell`（`188 SMs`、`128 MiB L2`、总显存 `95.59 GiB`，其中宿主机 9 个线上进程占用 `67.94 GiB`、剩余 `26.89 GiB`），成功拦截超 15 GiB 探针分配，退出后零显存残留。

### 7.3 常见踩坑与排查（Troubleshooting）

| 现象 / 报错信息 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| 执行 `make` 提示 `nvcc: not found` | CUDA 安装目录不在 `/usr/local/cuda` 或当前为纯 CPU 环境 | 指定 `make CUDA_HOME=/你的/cuda路径`，或使用 `make CPU_ONLY=1` 编译 CPU 工具链。 |
| `nvcc fatal : Unsupported gpu architecture 'sm_120a'` | 本机 CUDA 版本低于 12.8，不支持 Blackwell `sm_120a` | 升级至 CUDA 12.8+/13.x，或按本机显卡显式覆盖 `make ARCH=sm_89` / `make ARCH=sm_90`。 |
| 日志提示 `Clamping requested max_vram_mb=22528 MiB to 15360 MiB` | 默认的共享主机 15 GiB 安全护栏生效 | 这是符合预期的安全保护！仅当运行在独占单租户 24 GB+ 显卡上时，导出 `FLINT_ALLOW_HIGH_VRAM=1` 解锁。 |
| `Insufficient GPU headroom for co-located services` | 宿主机空闲显存低于 `申请量 + min_system_free_mb`（默认 `4096 MiB`） | 等待同卡线上服务释放显存、改用 `configs/vram_8g.conf`，或在独占机上调低 `min_system_free_mb`。 |
| `ModelConfig validation failed: d_model must be a non-zero multiple of 64` | 自定义 `.conf` 破坏了 Tensor Core / RoPE 对齐约束 | 确认 `d_model` 与 `d_ff` 为 `64` 的整数倍、`n_heads % n_kv_heads == 0`、`n_heads * head_dim == d_model` 且 `max_seq_len % 16 == 0`。 |
| 提示 `subcommand 'train' is not linked in this build yet` | 当前编译停留在 Milestone 0 骨架阶段 | 拉取对应 Milestone 的最新代码，并用 `make info` 核对 `CPP_SRCS` / `CU_SRCS` 源码已被扫描编入。 |

---

**下一章**：[第 02 章 — 24 核纯 C++20 数据清洗、去重与语料配比 →](02-data-pipeline.md)
