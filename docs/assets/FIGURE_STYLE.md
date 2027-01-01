# FlintLM Academic Figure & Empirical Plotting Specification

All figures in `docs/assets/` MUST follow **top-tier systems & ML publication style** (NeurIPS, ICML, OSDI, SOSP, MLSys — TikZ / PGFPlots / Matplotlib publication conventions). Consumer SaaS cards, neon/pastel gradients, drop shadows, pill badges, dotted web canvases, and dark marketing banners are **strictly prohibited**.

---

## 1. Visual Grammar (Hard Rules)

1. **Canvas & Framing**
   - Pure white paper background (`#FFFFFF`), thin `1px` neutral border (`#D0D7DE`), square or micro-rounded corners (`rx="0"` to `rx="2"`). This guarantees crisp readability on both GitHub Light and GitHub Dark themes without looking like a UI widget.
   - **Forbidden**: `linearGradient`, `feDropShadow`, dot-grid backgrounds, pill badges (`rx >= 8`), thick colored accent bars, and dark-mode marketing footers.
2. **Typography**
   - **Figure captions & math symbols**: Academic serif (`'Times New Roman', 'STIX Two Text', Georgia, serif`), italicized math identifiers (*B*, *T*, *D*, *V*, *N*, *W*_Q, *d*_ff, *O*(*N*)).
   - **Block labels, axes, ticks**: Clean sans-serif (`'Helvetica Neue', Helvetica, Arial, sans-serif`), normal/medium weight, restrained sizing (`9.5px`–`12.5px`).
   - **Filenames, binary headers, flags, tabular numbers**: Monospace (`'SFMono-Regular', Menlo, Consolas, monospace`).
   - Every figure ends with a canonical caption: `Figure N: <Concise title>. <Panel descriptions and notes>.`
3. **Color Palette (Okabe-Ito / Tol Muted Publication Palette)**
   - Primary ink: `#111827` (lines, arrows, primary text), `#4B5563` (secondary annotations), `#9CA3AF` / `#E5E7EB` (subtle dashed gridlines).
   - At most 4 muted semantic accents (light tint fill + dark muted stroke, matching TikZ `fill=color!8, draw=color!85!black`):
     - **Neutral Slate**: fill `#F7F8FA`, stroke `#374151`
     - **Academic Steel Blue**: fill `#EEF4FA`, stroke `#1F4E79` (Attention, Pretraining, main series)
     - **Muted Brick / Terracotta**: fill `#FBF2EF`, stroke `#A63A24` (Fused CUDA kernels, recompute, hard VRAM ceiling)
     - **Muted Pine / Sage**: fill `#EFF6F1`, stroke `#2E6B4E` (Data/Tokenizer, verified checks, safe zone)
     - **Muted Ochre / Indigo** *(only when >4 series needed in charts)*: fill `#FAF6EA` / `#F2F1F8`, stroke `#8C6516` / `#4A3F78`
   - All quantitative charts must remain distinguishable in grayscale (use dashed/dotted line styles, distinct markers, or subtle SVG hatch patterns alongside muted fills).
4. **Diagrams, Tables & Quantitative Plots**
   - **Architecture diagrams**: Orthogonal routing, crisp LaTeX stealth arrows (`1.1px`–`1.25px`), open circle `⊕` for residual additions, dashed grouping frames with plain corner labels.
   - **Tables inside figures**: **Booktabs three-line style** (`1.5px` top/bottom rules, `0.8px` header mid-rule, zero vertical rules, right-aligned numeric columns).
   - **Quantitative plots (Loss, `ncu`, Benchmarks)**: Open top and right spines (`spine-top/right: none`), crisp black left/bottom axes with tick marks, subtle dashed horizontal gridlines, direct data labels or compact top-right/bottom legends without heavy boxes.

---

## 2. Mandatory Empirical Figures Roadmap (Real Data Only)

Every empirical plot MUST be generated strictly from real, verified run logs (`.tsv` / `.csv` / `.json` / `ncu` outputs) — **never fabricated or interpolated**.

| Figure | File (`docs/assets/`) | Source Data / Stage | Content |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | `lifecycle_overview.svg` | Stage 0 (Architecture) | 7-stage end-to-end pure C++20/CUDA dataflow & binary handoff architecture |
| **Fig. 2** | `model_architecture.svg` | Stage 0 (Architecture) | Deep-narrow decoder layer graph, Booktabs hyperparameter table & parameter breakdown |
| **Fig. 3** | `vram_layout_15gb.svg` | Stage 0 (+ Stage 4 backfill) | 96 GiB host isolation, analytical vs. measured `MemoryArena` layout & GPU profiles |
| **Fig. 4** | `data_and_bpe_stats.svg` | Stage 1–2 (`data-tok` real logs) | Corpus filtering funnel (raw → cleaned → deduped), language mix & 32K BPE compression/throughput |
| **Fig. 5** | `kernel_ncu_profile.svg` | Stage 3 (`cuda-kernels` `ncu` CSV) | Naive vs. hand-tuned kernel HBM bandwidth (GB/s), WMMA vs. cuBLASLt TFLOPS & Roofline |
| **Fig. 6** | `pretrain_curves.svg` | Stage 4 (`train_*.tsv` real logs) | Multi-panel real training curves: Train/Val Loss & PPL vs. tokens (with annealing inset), LR & Grad Norm, tok/s / MFU / VRAM & NVML yield trace |
| **Fig. 7** | `posttrain_alignment.svg` | Stage 5 (`sft_*.tsv`, `dpo_*.tsv`) | SFT assistant-only loss curve + DPO reward margin & chosen/rejected log-prob trajectories |
| **Fig. 8** | `inference_and_benchmarks.svg` | Stage 6–7 (`bench_*.tsv`, `eval_*.json`) | BF16/INT8/W4A16 decode tok/s & TTFT & VRAM + peer model benchmark & token-efficiency Pareto frontier |
