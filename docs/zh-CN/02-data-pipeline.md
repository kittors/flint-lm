# 第 02 章 — 24 核纯 C++20 数据清洗、去重与语料配比

[**English**](../en/02-data-pipeline.md) | **简体中文** · [← 返回中文 README](../../README.zh-CN.md)

---

## 1. 设计动机与零 Python 数据架构

数据准备往往是大模型工程中最重度绑定 Python 生态的环节（`datasets`、`pyarrow`、`datatrove`、`pandas`）。**FlintLM** 彻底摆脱了这一整套 Python 栈：我们用纯 **C++20 24 核原生数据引擎**（`src/data/`）直接读取 `curl` 拉取的 **Apache Parquet（Snappy/GZIP）**、**JSONL**、**ZIP** 与纯文本语料，编译期不依赖任何第三方库（仅链接标准库 `libstdc++/libc/libm`，GZIP 通过运行时 `dlopen` 按需加载 `libz`，可选 `.zst` 归档支持流式 `zstd -dc`；而本项目全量 Parquet Snappy 分片 100% 进程内纯 C++ 解码）。

四大核心工程设计让数据管线兼顾极致吞吐与完全可审计性：
1. **原生多格式二进制读取器（`src/data/format_readers.{hpp,cpp}`）**：内置手写 RFC 8259 JSON 解析器、手写 Snappy 解压器、纯 C++ ZIP 读取器，以及原生 **Thrift Compact Protocol Apache Parquet 读取器**（同时支持标量列与嵌套 `LIST` 列）。
2. **NUL 分隔 `.fdoc` 中间语料流**：清洗后文档以 `'\0'` 单字节定界，免转义且在数十 GB 级多线程流水线中实现 $O(1)$ 零拷贝切分。
3. **100% 精确恒等漏斗审计**：进入 `flint data clean` 与 `flint data dedup` 的每一篇文档都精确计入留存或明确丢弃桶——已在 **3,138,503 篇原始文档（16.14 GiB）** 上实测验证逐篇恒等。
4. **严格评测集 13-gram 防污染**：在产出最终预训练语料前，Stage 2 对全部 6 大公开评测集建立 **1,267,562 条 13-gram 指纹索引**，自动剔除任何命中评测集的训练文档。

<p align="center">
  <img src="../assets/data_and_bpe_stats.svg" alt="图 4：纯 C++20 语料清洗漏斗与 32K Byte-Level BPE 性能全景图" width="100%"/>
</p>

---

## 2. 100% 公开开源语料清单（`data/manifest.json`）

所有数据源 URL、开源许可证、SHA-256 校验值、清洗阈值与配比均固化在 [`data/manifest.json`](../../data/manifest.json)。全部语料均为 **100% 公开非门控（non-gated）数据集**，标准 `curl` 即可免登录直连拉取（`scripts/01_fetch_data.sh` 内置 `HF_ENDPOINT` 连通探测与 `https://hf-mirror.com` 自动回退）。

### 2.1 Flint-320M 全量预训练清洗与去重精确漏斗

| 数据源 | 开源协议 | 原始文档数 (`MiB`) | 24核清洗速率 | 24核去重速率 | 净留文档数 | 净留体积 | 最终占比 |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| `HuggingFaceFW/fineweb-edu` (`sample/10BT`, 2 分片) | `ODC-BY-1.0` | `1,455,000` (`6,620.44`) | `220.46 MB/s` | `221.21 MB/s` | `1,445,558` | `6,525.44 MiB` | **43.3%** |
| `opencsg/Fineweb-Edu-Chinese-V2.1` (`4_5` 分, 300 分片) | `Apache-2.0` | `538,664` (`4,340.83`) | `237.63 MB/s` | `178.09 MB/s` | `523,379` | `4,165.63 MiB` | **27.7%** |
| `codeparrot/codeparrot-clean` (3 分片) | `MIT/BSD/Apache` | `300,000` (`2,953.41`) | `175.11 MB/s` | `261.51 MB/s` | `238,703` | `1,906.46 MiB` | **12.7%** |
| `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | `ODC-BY-1.0` | `376,289` (`1,345.64`) | `246.42 MB/s` | `258.05 MB/s` | `371,968` | `1,326.27 MiB` | **8.8%** |
| `Skywork/SkyPile-150B` (shard 0) | `Skywork Community` | `468,550` (`1,262.53`) | `290.20 MB/s` | `182.25 MB/s` | `425,635` | `1,139.64 MiB` | **7.6%** |
| **合计（100% 精确审计恒等）** | — | **`3,138,503` (`16.14 GiB`)** | `175–290 MB/s` | `178–262 MB/s` | **`3,005,243`** | **`15,063.44 MiB`** | **100%** |

> **漏斗恒等审计公式**：
> $$\underbrace{3{,}138{,}503}_{\text{原始输入}} - \underbrace{56{,}964}_{\text{Stage 1 启发式丢弃}} - \underbrace{76{,}296}_{\text{Stage 2 去重与 13-gram 防污染}} = \mathbf{3{,}005{,}243\text{ 篇净留文档}}\quad (\text{文档留存 }\mathbf{95.75\%}\;/\;\text{字节留存 }\mathbf{91.17\%})$$

### 2.2 全套下游语料产物清单（全部通过 `mmap` 完整性校验）

| 语料产物 | 用途 | 规模 / 条数 | 磁盘体积 | 配比与说明 |
| :--- | :--- | :---: | :---: | :--- |
| `pretrain_125m_train.fbin` | Flint-125M 首轮全闭环预训练 | **`634,717,313` tokens** | `1,210.63 MiB` | 中英代码均衡配比（`4.251 B/tok`） |
| `pretrain_320m_train.fbin` | Flint-320M 主力旗舰预训练 | **`3,943,305,197` tokens** | `7,521.26 MiB` | 5 源 Wave 2 混合（`4.006 B/tok`, `max_id=32767`） |
| `anneal_hq.fbin` | 高质量末期退火语料 | **`512,343,565` tokens** | `977.22 MiB` | 42% Cosmopedia + 43% 4–5 分中文教材 + 15% 代码 |
| `en_val.fbin` / `zh_val.fbin` / `wikitext2_test.fbin` | 严格留出验证与困惑度分片 | `16.19M` / `17.80M` / `362K` tok | `31` / `34` / `0.7 MiB` | 与训练集及分词器训练集严格零重叠 |
| `sft/clean/sft_train.jsonl` | 中英多轮 ChatML 指令微调 | **`107,300` 条**（`274,569` 轮） | `238.57 MiB` | 43.5K COIG-CQIA 中文 + 3.8K Hermes JSON + 60K SlimOrca 英文 |
| `dpo/clean/dpo_train.jsonl` | 中英双语偏好对齐对 | **`28,691` 对** | `86.97 MiB` | 统一 `{system, prompt, chosen, rejected}` 格式 |
| `eval/clean/*.{txt,jsonl}` | 6 大公开评测集 | WT2、HS (`10,042`)、PIQA (`1,838`)、ARC-E (`2,376`)、ARC-C (`1,172`)、C-Eval (`196`) | 标准化 JSONL/TXT | 全部 13-gram 已纳入预训练防污染索引 |

---

## 3. 核心算法与数据结构剖析

```mermaid
flowchart LR
    RAW["原始 Parquet / JSONL / ZIP / GZ / ZST"] --> DEC["format_readers.cpp (Thrift Compact + Snappy + RFC8259 JSON)"]
    DEC --> CLN["Stage 1: cleaner.cpp (UTF-8 修复 + 质量阈值 + 模板过滤 + PII 脱敏)"]
    CLN --> DED1["Stage 2a: 精确 128-bit SplitMix 哈希去重"]
    DED1 --> DED2["Stage 2b: 64-bit SimHash + 4x16-bit 分段 LSH (H <= 3)"]
    DED2 --> DEC13["Stage 2c: 13-gram 评测集防污染 (127 万条索引)"]
    DEC13 --> MIX["Stage 3: 确定性固定种子混合器 -> .fdoc"]
```

### 3.1 Stage 1 — 24 核启发式质量清洗器（`src/data/cleaner.cpp`）

每个工作线程按 `CleanConfig`（`src/data/data_pipeline.hpp`）无锁并行过滤文档批次：
1. **严格 UTF-8 校验与净化**：剔除 NUL、C0 控制字符、BOM（`0xEF 0xBB 0xBF`）与零宽隐形字符；非法 UTF-8 字节占比超过 `5%` 的损坏文档直接丢弃（`drop_empty_or_utf8 = 447`）。
2. **长度与符号密度约束**：强制 `120 <= bytes <= 262,144`（过滤碎片 `198` 篇、超大压缩转储 `516` 篇）、最少 `40` 个 Unicode 码点、非字母/汉字元符号占比上限 `0.35`（代码放宽至 `0.55`）、数字占比上限 `0.40`（代码 `0.45`；共筛除 `1,272` 篇）。
3. **重复度与网页模板抑制**：过滤重复行占比 `> 35%`、重复 24 字节 Shingle 占比 `> 25%` 及连续重复字符 `> 64` 的低信息内容——共精准清理 **`54,527` 篇高重复文档**（占 Stage 1 总丢弃量的 95.7%）以及 `4` 篇 Cookie/404 模板页。
4. **个人隐私（PII）脱敏**：对自然语言语料中的邮箱（`<EMAIL>`）、中国 11 位手机号（`<PHONE>`）与 18 位身份证号（`<ID_NUM>`）执行就地脱敏（共脱敏 **`50,996` 处**；代码语料自动跳过以保留数字常量）。

### 3.2 Stage 2 — 两阶段去重与 13-Gram 评测防污染（`src/data/dedup.cpp`）

1. **精确去重（128-bit SplitMix 规范哈希）**：将文本小写化并折叠空白后计算 `(u64 hi, u64 lo)` 双 64 位指纹，精准剔除 **`49,122` 篇完全重复文档**。
2. **近似去重（64-bit SimHash + 4×16-bit 分段 LSH）**：在 9 字节滑动 Shingle 上计算 64 位 SimHash，并拆分为 **4 段 16-bit 桶**。根据鸽巢原理，任何 **汉明距离 ≤ 3** 的近似文档必在至少一个 16-bit 分段完全碰撞，无需 $O(N^2)$ 两两比对即可实现 **100% 召回**，共清除 **`26,231` 篇近似重复文档**。
3. **评测集 13-Gram 防污染**：索引全部 6 大评测集的 `1,267,562` 条词/汉字 13-gram，命中即剔除训练文档，共隔离 **`943` 篇潜在污染样本**。

### 3.3 Stage 3 — 确定性配比混合器（`src/data/mixer.cpp`）

接收带权重的 `.fdoc` 列表（`--source name:path:weight[:max_bytes]`），使用固定随机种子（`--seed 42`）执行确定性交织采样，保证任何人运行相同命令都能得到逐字节一致的混合语料。

---

## 4. 一键复现命令与踩坑排查

### 4.1 编译、运行 72 项单测与端到端数据流水线

```bash
# 1. 编译纯 C++20 `flint` 与 72 项数据/分词全覆盖单测（无需 GPU 即可在任意机器编译）
make -j$(nproc) CPU_ONLY=1 flint build/test_data_tok

# 2. 运行全部 72 项单元测试（JSON/Snappy、清洗、PII、SimHash、13-gram、BPE、.fbin mmap）
./build/test_data_tok
# 预期输出：[PASS] test_data_tok: passed=72 failed=0

# 3. 拉取 100% 公开非门控开源语料（可通过 FLINT_DATA_DIR 指定存放路径）
export FLINT_DATA_DIR=./data/corpus
bash scripts/01_fetch_data.sh --preset 125m    # 快速拉取 ~3 GB，满足 Flint-125M 完整闭环
# 或拉取 Flint-320M 旗舰全量语料（约 16 GiB 原始文件）：
bash scripts/01_fetch_data.sh --preset 320m

# 4. 执行 100% 纯 C++20 清洗、去重、13-gram 防污染、32K BPE 训练与 .fbin 打包
bash scripts/02_prepare_corpus.sh --preset 125m
# 或执行 Flint-320M 全量 + 512M 退火集打包：
bash scripts/02_prepare_corpus.sh --preset 320m

# 5. 零 Python 直接预览任意 Apache Parquet 文件内容：
./build/flint data inspect-parquet --input "$FLINT_DATA_DIR/raw/en_cosmopedia/train-00000.parquet" --preview 2
```

### 4.2 常见踩坑与排查（Troubleshooting）

| 现象 / 报错信息 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| 拉取 HuggingFace 数据超时或极慢 | 当前网络直连 `huggingface.co` 受限 | `scripts/01_fetch_data.sh` 已内置连通探测并自动切换 `https://hf-mirror.com`，亦可手动 `export HF_ENDPOINT=https://hf-mirror.com`。 |
| 读取可选 `.zst` 归档失败 | 精简系统未安装 `zstd` 命令行工具 | 安装 `zstd`（`apt install zstd` / `brew install zstd`）；本项目全量 Parquet Snappy 分片均由内置手写 Snappy 100% 进程内解码，零外部压缩库依赖。 |
| `test_data_tok` 耗时异常偏慢 | 误用 `DEBUG=1`（`-O0`）编译 | 使用默认 `-O3` 重编：`make -j$(nproc) CPU_ONLY=1 build/test_data_tok`。 |
| 320M 全量去重内存占用较高 | `dedup` 在内存中常驻 128-bit 精确表、4×16-bit LSH 索引与 127 万条 13-gram | 314 万篇全量去重约占 6–10 GiB 主机内存；16 GiB 内存机器建议分源去重或使用 `--preset 125m`。 |

---

**章节导航**：[← 第 01 章：架构设计与 15 GiB 显存工程](01-architecture.md) · [第 03 章：从零纯 C++20 实现 Byte-Level 32K BPE 分词器 →](03-bpe-tokenizer.md)
