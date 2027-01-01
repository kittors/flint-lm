# 第 03 章 — 从零纯 C++20 实现 Byte-Level 32K BPE 分词器

[**English**](../en/03-bpe-tokenizer.md) | **简体中文** · [← 返回中文 README](../../README.zh-CN.md)

---

## 1. 设计动机与词表契约

分词器定义了自然语言与底层 Tensor Core 之间的桥梁。**FlintLM** 不链接 SentencePiece、Rust/Python `tokenizers` 或 `tiktoken`，而是在纯 **C++20**（`src/tokenizer/bpe.{hpp,cpp}`、`tokenizer_cli.cpp`）中从零手写了完整的 **Byte-Level BPE** 训练器、多线程无锁编码器、流式 UTF-8 解码器与 `mmap` 零拷贝 `.fbin` 分片打包器。

为何选择 **32,768 字节级 BPE**？
- **零 `<unk>` 100% 字节无损**：ID `8..263` 完整覆盖全部 256 个原始字节（`0x00..0xFF`），任意英文、汉字、生僻字、Emoji、代码或二进制控制字符均可 **100% 逐字节无损往返**。
- **硬件 2 的幂次对齐**：`vocab_size = 32,768`（$2^{15}$）完美对齐融合交叉熵的 128-bit `uint4` 向量化访存与 Tied LM Head 的 `WMMA_BN = 128` 矩阵分块，同时恰好落入紧凑的 `uint16_t` 存储范围（`.fbin` 每 Token 仅 2 字节）。
- **中英双语均衡压缩**：在 **45% 英文 / 45% 中文 / 10% 代码** 均衡配比的 `600.12 MiB` 语料上训练，避免纯英文主导分词器把单个汉字切碎为 2–3 个字节 Token 的序列长度膨胀惩罚。

<p align="center">
  <img src="../assets/data_and_bpe_stats.svg" alt="图 4：纯 C++20 语料清洗漏斗与 32K Byte-Level BPE 性能全景图" width="100%"/>
</p>

---

## 2. 核心算法与纯 C++20 极速实现（`src/tokenizer/bpe.cpp`）

### 2.1 手写 UTF-8 状态机预分词器
标准库 `std::regex` 性能低下且缺乏完整 Unicode 类别支持。`bpe.cpp` 采用零堆分配的**手写 UTF-8 状态机**执行预分词：
- 干净切分英文缩写、字母词、汉字串与标点，杜绝跨语义边界粘连。
- 引入 **3 位数字分组（3-digit chunking）**（借鉴 GPT-4 / Llama-3），避免长数字污染合并词表同时保持数值推理一致性。
- 保留英文单词前导空格合并（如 `" the"`），并允许高频双字/多字中文词跨越 UTF-8 字节边界自由合并。

### 2.2 24 核增量优先队列 BPE 训练（全程仅 `18.97s`）

朴素 BPE 在每轮合并时全量重扫语料，复杂度高达 $O(M \cdot N)$。FlintLM 凭借三层数据结构优化，在 24 核 CPU 上仅用 **18.97 秒**即完成了 **`600.12 MiB`（`116,575` 篇文档）** 的 `32,504` 次合并训练：

```mermaid
flowchart LR
    CORP["600.12 MiB 均衡语料 (45% EN / 45% ZH / 10% Code)"] --> PT["24 核手写 UTF-8 预分词 (8.08s @ 77.9 MB/s)"]
    PT --> DED["唯一切块词频归并表 (Top-K <= 150 万切块)"]
    DED --> PQ["最大堆优先队列 + Pair -> 切块倒排索引"]
    PQ --> MG["32,504 次局部增量合并 (10.24s, 零全量重扫)"]
    MG --> FTOK["序列化写入 FLNTTOK1 (.ftok · 969 KiB)"]
```

1. **并行预分词去重压缩（`8.08s` @ `77.9 MB/s`）**：24 线程并行预分词为局部词频表后归并为唯一切块表（`max_unique_chunks = 1,500,000`，过滤 `min_chunk_freq = 2` 以下长尾孤立噪点）。
2. **倒排索引增量合并（`32,504` 次合并仅 `10.24s`）**：维护 `(pair_freq, pair_id)` 最大堆与 `pair -> 所属切块集合` 倒排表；每次弹出最高频相邻对 `(a, b)` 时仅就地更新受影响的相邻对频次，绝不重扫无关切块，并通过 `max_token_bytes = 32` 拦截异常超长垃圾词条。
3. **紧凑 `.ftok` 序列化（`969 KiB`，SHA-256 `1cbccfde...`）**：严格按 [`include/flint/format.hpp`](../../include/flint/format.hpp) 写出 64B `FtokHeader` + `32,504 × 16B` `FtokMergeRule` + `32,768 × 8B` `FtokVocabEntry` + 尾部原始字节池。

### 2.3 极速无锁多线程编码（`411.26 MB/s`）与流式 UTF-8 解码

- **开放寻址 Flat-Hash 合并表**：加载 `.ftok` 时，全部 `32,504` 条 `(left_id, right_id) -> (merged_id, rank)` 规则构建在缓存友好的 2 次幂开放寻址扁平哈希表中，消除 `std::unordered_map` 链表指针追踪开销。
- **线程局部 Zipf 高频缓存**：利用自然语言预分词切块极度偏斜的 Zipf 分布，每个工作线程独享局部缓存将高频切块直接映射至最终 `u16` Token 序列——24 核间**零锁竞争**，且保证与单线程顺序编码**逐比特完全一致**。
- **流式防乱码 `Utf8StreamDecoder`**：由于生僻汉字（3 字节）或 Emoji（4 字节）在流式生成中可能被拆成两个连续单字节 Token，`Utf8StreamDecoder::push()` 自动暂存末尾不完整 UTF-8 字节直至下一 Token 补齐码点，确保 HTTP SSE 与终端对话零乱码（无 `U+FFFD` 替换符）。
- **零拷贝 `FbinReader` 与缓冲 `FbinWriter`**：`FbinReader::open()` 直接通过 `mmap(PROT_READ)` 映射整块 `.fbin`，原地校验魔数 `FLNTBIN1`、文件完整性与 `max_token_id < vocab_size`。

---

## 3. 24 核压缩率与编码吞吐实测（Ultra 9 285K）

以下全部数据均使用 `flint_bpe_32k.ftok`（`969 KiB`）在 `kzhy` 上实测获得，所有分片均通过 100% 字节无损往返验证：

| 评测集 / 语料分片 | 原始体积 | 产出 Token 总数 | 字节 / Token | 字符 / Token | 编码吞吐 | 线程 / 耗时 |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| **英文留出验证集 (`en_val`, C4 val)** | `64.04 MiB` | `16,185,825` | **`4.149`** | `4.126` | **`411.26 MB/s`** | `24 核` |
| **中文留出验证集 (`zh_val`, Fineweb-Edu-Zh 4–5)** | `71.10 MiB` | `17,803,275` | **`4.188`** | **`1.470`** | **`134.09 MB/s`** | `24 核` |
| **开源代码 (`codeparrot`, 64 MiB 测速集)** | `64.00 MiB` | *内存测速集* | **`2.960`** | `2.959` | **`389.39 MB/s`** | `24 核` |
| **WikiText-2 Test** | `1.23 MiB` | `362,404` | **`3.561`** | — | — | — |
| **Flint-125M 预训练混合集** | `2.51 GiB` | `634,717,313` | **`4.251`** | — | **`278.14 MB/s`** | `24 核` (`9.70s`) |
| **高质量退火混合集 (`anneal_hq`)** | `2.00 GiB` | `512,343,565` | **`4.192`** | — | — | — |
| **Flint-320M 预训练混合集** | `14.71 GiB` | `3,943,305,197` | **`4.006`** | — | **`184.02 MB/s`** | `16 核` (`85.85s`) |

> **如何理解中文 `4.188 B/tok` 的压缩水准？** 常见 UTF-8 汉字每个占 `3` 字节，**`4.188 B/tok` 折合平均每个 Token 编码 `1.470` 个汉字**——大量高频双字中文词直接由单个 Token 表示，在仅 32K 紧凑词表下达到了与主流中英双语大模型相当的编码效率。

---

## 4. 一键复现命令与踩坑排查

### 4.1 训练、测速、打包与校验 `.ftok` / `.fbin`

```bash
# 1. 编译纯 C++20 `flint` 与 72 项全覆盖单测
make -j$(nproc) CPU_ONLY=1 flint build/test_data_tok
./build/test_data_tok

# 2. 从清洗后的 .fdoc 语料训练 32,768 词表 Byte-Level BPE（24 核仅需 ~19s）
./build/flint tokenizer train \
    --input "$FLINT_DATA_DIR/clean/bpe_train_mix.fdoc" \
    --output "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --vocab-size 32768 --threads 24

# 3. 检查分词器信息并实测任意文件的编码吞吐与字节无损往返
./build/flint tokenizer inspect \
    --model "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --bench "$FLINT_DATA_DIR/clean/en_val_clean.fdoc" --threads 24

# 4. 将清洗后的 .fdoc 并行打包为零拷贝 mmap .fbin 分片（文档末尾自动追加 <|endoftext|>=0）
./build/flint tokenizer encode \
    --model "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --input "$FLINT_DATA_DIR/clean/pretrain_320m_mix.fdoc" \
    --output "$FLINT_DATA_DIR/tokenized/pretrain_320m_train.fbin" \
    --threads 16

# 5. 校验 .fbin 64B 头部、文件长度、最大 Token ID (< 32768) 并解码预览前 64 个 Token
./build/flint tokenizer verify-fbin \
    --input "$FLINT_DATA_DIR/tokenized/pretrain_320m_train.fbin" \
    --model "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --preview 64
```

### 4.2 常见踩坑与排查（Troubleshooting）

| 现象 / 报错信息 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| `<\|im_start\|>` 等特殊标记被拆成普通 ASCII 字符 | `encode(text, allow_special=false)` 默认将其视为普通文本（防止网页爬虫语料注入伪造控制符！） | 在 ChatML SFT/DPO 与推理拼装路径中显式传入 `allow_special = true`，使 ID `0..7` 原子输出。 |
| 流式输出中文偶发 `U+FFFD` 替换符 | 对单个 Token 独立解码导致多字节 UTF-8 被截断 | 所有流式输出路径必须经过 `flint::Utf8StreamDecoder::push()` 缓冲并在生成结束时调用 `flush()`。 |
| `verify-fbin` 报错 `Truncated .fbin shard file` | 编码进程异常中断，未执行 `FbinWriter::finalize()` 回写 64B 头中的 `num_tokens` | 重新执行 `flint tokenizer encode` 并通过 `flint tokenizer verify-fbin` 复核。 |
| 极小样本训练出的词表小于 `32,768` | 语料过小导致高频对提前低于 `min_pair_freq` | 提供更大语料，或在玩具测试中传入 `--min-freq 1`。 |

---

**章节导航**：[← 第 02 章：24 核纯 C++20 数据清洗与去重](02-data-pipeline.md) · [第 04 章：面向 Blackwell 与多代架构的高性能手写 CUDA 算子 →](04-cuda-kernels.md)
