#!/usr/bin/env node
/**
 * Zero-dependency static documentation site generator for FlintLM.
 * Reads mirrored docs/en/*.md, docs/zh-CN/*.md, and docs/assets/*.svg,
 * compiles syntax-highlighted pages with Phosphor icons, Light/Dark themes,
 * KaTeX math, Mermaid diagrams, figure Lightbox, and full-text search index.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { iconSvg } from "./icons.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const DOCS_EN = path.join(ROOT, "docs", "en");
const DOCS_ZH = path.join(ROOT, "docs", "zh-CN");
const DOCS_ASSETS = path.join(ROOT, "docs", "assets");
const SITE_ASSETS = path.join(__dirname, "assets");
const DIST = path.join(__dirname, "dist");
const REPO_URL = "https://github.com/kittors/flint-lm";

const CHAPTERS = [
  {
    slug: "01-architecture",
    num: "01",
    group: "core",
    icon: "stack",
    en: {
      title: "Architecture, Binary Formats, and 15 GiB VRAM",
      short: "Architecture & 15 GiB VRAM",
      summary: "Deep-narrow 125M/320M layout, packed binary headers (.fbin/.ftok/.flint/.fckpt), and per-PID NVML safety guard.",
    },
    zh: {
      title: "架构设计、二进制契约与 15 GiB 显存工程",
      short: "架构与 15 GiB 显存",
      summary: "125M 与 320M 深窄结构设计、四大零拷贝二进制格式契约，以及共享生产卡的按 PID 礼让守卫。",
    },
  },
  {
    slug: "02-data-pipeline",
    num: "02",
    group: "core",
    icon: "funnel",
    en: {
      title: "24-Core Pure C++20 Data Cleaning and Deduplication",
      short: "Data Pipeline",
      summary: "Native C++20 Parquet and JSONL parsing, PII masking, exact/SimHash deduplication, and 13-gram eval decontamination.",
    },
    zh: {
      title: "24 核纯 C++20 数据清洗、去重与防污染",
      short: "数据清洗与去重",
      summary: "零 Python 原生 Parquet/JSONL 解析、PII 脱敏、两阶段去重与 13-gram 评测防泄露拦截。",
    },
  },
  {
    slug: "03-bpe-tokenizer",
    num: "03",
    group: "core",
    icon: "codeBlock",
    en: {
      title: "Byte-Level 32K BPE Tokenizer from Scratch",
      short: "32K BPE Tokenizer",
      summary: "From-scratch incremental heap BPE trainer (18.97 s), 8 fixed ChatML IDs, and 411 MB/s multi-threaded .fbin packer.",
    },
    zh: {
      title: "从零手写 Byte-Level 32K BPE 分词器",
      short: "32K BPE 分词器",
      summary: "增量优先队列 BPE 训练（18.97 秒）、8 个固定 ChatML 控制符，以及 411 MB/s 多线程 .fbin 打包。",
    },
  },
  {
    slug: "04-cuda-kernels",
    num: "04",
    group: "core",
    icon: "cpu",
    en: {
      title: "Hand-Tuned Blackwell and Multi-Arch CUDA Kernels",
      short: "CUDA Kernels",
      summary: "FlashAttention-2 v3 PTX mma.m16n8k16 (192.6 TF), fused RMSNorm/RoPE/SwiGLU/CE, W4A16 GEMV, and triple sanitizer checks.",
    },
    zh: {
      title: "Blackwell 与多架构手写 CUDA 算子库",
      short: "手写 CUDA 算子",
      summary: "FlashAttention-2 v3 内联 PTX（192.6 TF）、融合 RMSNorm/RoPE/SwiGLU/CE、量化 GEMV 与三连内存安全审计。",
    },
  },
  {
    slug: "05-pretraining",
    num: "05",
    group: "core",
    icon: "chartLine",
    en: {
      title: "Pretraining Engine, Selective Checkpointing, and Loss Curves",
      short: "Pretraining Engine",
      summary: "Static MemoryArena, selective activation checkpointing (89.7K tok/s at 12.28 GiB), async loss, and real convergence logs.",
    },
    zh: {
      title: "预训练引擎、选择性重计算与真实收敛曲线",
      short: "预训练与收敛曲线",
      summary: "静态显存池、选择性激活重计算（89.7K tok/s @ 12.28 GiB）、零气泡异步 Loss 与真实双模型收敛曲线。",
    },
  },
  {
    slug: "06-sft-and-dpo",
    num: "06",
    group: "core",
    icon: "sliders",
    en: {
      title: "Post-Training Alignment: ChatML SFT, DPO, and Distillation",
      short: "SFT, DPO & Distillation",
      summary: "Assistant-only SFT masking, RPO-anchored DPO fixing negative reward drift, and zero-Python POSIX-socket Qwen4 distillation.",
    },
    zh: {
      title: "后训练对齐：ChatML SFT、防漂移 DPO 与蒸馏",
      short: "SFT、DPO 与蒸馏",
      summary: "严格 Assistant 损失掩码、根治 125M 负漂移的均衡 DPO，以及纯 POSIX Socket 并发 Qwen4 蒸馏。",
    },
  },
  {
    slug: "07-inference-and-benchmarks",
    num: "07",
    group: "core",
    icon: "lightning",
    en: {
      title: "Quantization, CUDA Graph Server, and Peer Benchmarks",
      short: "Inference & Benchmarks",
      summary: "INT8/W4A16 export, Paged KV Cache, single-capture CUDA Graph (2,057 tok/s), epoll SSE server, and equal-scale benchmarks.",
    },
    zh: {
      title: "离线量化、CUDA Graph 推理服务与同体量评测",
      short: "推理服务与评测",
      summary: "INT8/W4A16 量化导出、Paged KV Cache、单次捕获 CUDA Graph（2,057 tok/s）、epoll SSE 服务与同体量实测。",
    },
  },
  {
    slug: "08-engineering-postmortems",
    num: "08",
    group: "postmortem",
    icon: "wrench",
    en: {
      title: "Hard Problems, Postmortems, and Full Engineering Path",
      short: "Hard Problems & Fixes",
      summary: "Seven real bugs and bottlenecks we hit on hardware, how we isolated each root cause, exact fixes, and the 5-stage path.",
    },
    zh: {
      title: "工程攻坚、排雷实录与全链路演进路径",
      short: "踩坑排雷与演进路径",
      summary: "实机撞过的 7 个真实硬坑、定位证据、代码级根治方案，以及从零走到 6.55B 满血训练的五阶段路径。",
    },
  },
];

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function slugify(text, seen) {
  let base = text
    .toLowerCase()
    .replace(/<[^>]+>/g, "")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/[^\p{L}\p{N}\s-]/gu, "")
    .trim()
    .replace(/\s+/g, "-");
  if (!base) base = "section";
  let slug = base;
  let i = 2;
  while (seen.has(slug)) {
    slug = `${base}-${i++}`;
  }
  seen.add(slug);
  return slug;
}

// Build-time zero-runtime syntax highlighter (C/C++/CUDA, Bash/Makefile, JSON, BibTeX)
function highlightCode(code, langRaw) {
  const lang = (langRaw || "").toLowerCase().trim();
  const escaped = escapeHtml(code);

  if (["c", "cpp", "c++", "cuda", "cu", "hpp", "h"].includes(lang)) {
    const tokens = [];
    const stash = (cls, raw) => {
      const idx = tokens.length;
      tokens.push(`<span class="${cls}">${raw}</span>`);
      return `\u0000T${idx}\u0000`;
    };
    let s = escaped;
    // Comments & strings first
    s = s.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, (m) => stash("tok-cmt", m));
    s = s.replace(/&quot;(?:\\.|[^&]|&(?!quot;))*?&quot;/g, (m) => stash("tok-str", m));
    // Preprocessor lines
    s = s.replace(/(^|\n)([ \t]*#[a-zA-Z_][^\n]*)/g, (_, p, d) => `${p}${stash("tok-pp", d)}`);
    // Keywords & CUDA qualifiers
    s = s.replace(
      /\b(alignas|auto|bool|break|case|catch|class|const|constexpr|continue|default|delete|do|else|enum|explicit|extern|false|for|if|inline|namespace|new|noexcept|nullptr|operator|override|private|protected|public|return|sizeof|static|static_assert|struct|switch|template|this|throw|true|try|typedef|typename|using|virtual|void|while|__global__|__device__|__host__|__shared__|__forceinline__|__restrict__|asm|volatile)\b/g,
      (m) => stash("tok-kw", m)
    );
    // Common C++/CUDA types
    s = s.replace(
      /\b(int|float|double|char|size_t|uint8_t|uint16_t|uint32_t|uint64_t|int8_t|int32_t|int64_t|u8|u16|u32|u64|f32|bf16|nv_bfloat16|nv_bfloat162|uint4|float4|dim3|cudaStream_t|cudaError_t|cudaGraph_t|cudaGraphExec_t|std|string|vector|Status|MemoryArena|NvmlGuard|ModelConfig)\b/g,
      (m) => stash("tok-type", m)
    );
    // Numbers
    s = s.replace(/\b(0x[0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[uUlLfF]*)\b/g, (m) => stash("tok-num", m));
    return s.replace(/\u0000T(\d+)\u0000/g, (_, i) => tokens[Number(i)]);
  }

  if (["bash", "sh", "shell", "zsh", "makefile", "make"].includes(lang)) {
    const tokens = [];
    const stash = (cls, raw) => {
      const idx = tokens.length;
      tokens.push(`<span class="${cls}">${raw}</span>`);
      return `\u0000T${idx}\u0000`;
    };
    let s = escaped;
    s = s.replace(/(^|\s)(#[^\n]*)/g, (_, p, c) => `${p}${stash("tok-cmt", c)}`);
    s = s.replace(/&quot;(?:\\.|[^&]|&(?!quot;))*?&quot;|'[^']*'/g, (m) => stash("tok-str", m));
    s = s.replace(/\b(export|bash|make|git|cd|mkdir|cat|echo|if|then|else|fi|for|in|do|done|set|curl|gh|ssh|sudo|cmake|nvcc|g\+\+)\b/g, (m) => stash("tok-kw", m));
    s = s.replace(/(--[a-zA-Z0-9_-]+)/g, (m) => stash("tok-type", m));
    s = s.replace(/(\$[A-Za-z_][A-Za-z0-9_]*|\$\{[^}]+\}|\$\([^)]+\))/g, (m) => stash("tok-fn", m));
    return s.replace(/\u0000T(\d+)\u0000/g, (_, i) => tokens[Number(i)]);
  }

  if (lang === "json" || lang === "jsonl") {
    const tokens = [];
    const stash = (cls, raw) => {
      const idx = tokens.length;
      tokens.push(`<span class="${cls}">${raw}</span>`);
      return `\u0000T${idx}\u0000`;
    };
    let s = escaped;
    s = s.replace(/(&quot;[^&]*?&quot;)(\s*:)/g, (_, k, c) => `${stash("tok-type", k)}${c}`);
    s = s.replace(/&quot;(?:\\.|[^&]|&(?!quot;))*?&quot;/g, (m) => stash("tok-str", m));
    s = s.replace(/\b(true|false|null)\b/g, (m) => stash("tok-kw", m));
    s = s.replace(/\b(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b/g, (m) => stash("tok-num", m));
    return s.replace(/\u0000T(\d+)\u0000/g, (_, i) => tokens[Number(i)]);
  }

  if (lang === "bibtex") {
    let s = escaped;
    s = s.replace(/(@\w+)/g, '<span class="tok-kw">$1</span>');
    s = s.replace(/\b(title|author|year|url|license)\b/g, '<span class="tok-type">$1</span>');
    return s;
  }

  return escaped;
}

function rewriteHref(href, lang, relBase) {
  if (!href) return "#";
  if (/^(https?:|mailto:|#)/.test(href)) return href;

  // Cross-language or sibling chapter markdown links
  const mdMatch = href.match(/^(?:\.\.\/(en|zh-CN)\/|\.\/)?(\d{2}-[a-z0-9-]+)\.md(#.*)?$/i);
  if (mdMatch) {
    const targetLang = mdMatch[1] ? (mdMatch[1] === "zh-CN" ? "zh" : "en") : lang;
    const slug = mdMatch[2];
    const hash = mdMatch[3] || "";
    return `${relBase}${targetLang}/${slug}/${hash}`;
  }

  if (href.endsWith("README.zh-CN.md")) return `${relBase}zh/`;
  if (href.endsWith("README.md")) return `${relBase}en/`;

  // Asset links
  const assetMatch = href.match(/(?:^|\/)assets\/([^#?]+)$/);
  if (assetMatch) return `${relBase}assets/${assetMatch[1]}`;

  // Repository source file links (Makefile, configs/*, src/*, include/*, LICENSE, scripts/*, data/*)
  const cleanRepoPath = href.replace(/^(\.\.\/)+/, "").replace(/^\.\//, "");
  return `${REPO_URL}/blob/main/${cleanRepoPath}`;
}

function renderInline(text, lang, relBase, placeholders = null) {
  const isRoot = placeholders === null;
  const bag = placeholders || [];
  const stash = (html) => {
    const idx = bag.length;
    bag.push(html);
    return `\u0001P${idx}\u0001`;
  };

  let s = text;
  // Inline code first so math/markdown inside code is untouched
  s = s.replace(/`([^`]+)`/g, (_, code) => stash(`<code>${escapeHtml(code)}</code>`));
  // Protect inline LaTeX math $...$ (single line, non-empty, not starting/ending with space)
  s = s.replace(/\$([^\n$]+?)\$/g, (m, inner) => {
    if (/^\s|\s$/.test(inner) || (/^\d/.test(inner) && !/[\\^_{}=+\-*/]/.test(inner))) return m;
    return stash(`$${escapeHtml(inner)}$`);
  });
  // Protect inline <sub>/<sup> tags if present
  s = s.replace(/<(sub|sup)>([\s\S]*?)<\/\1>/gi, (_, tag, inner) =>
    stash(`<${tag.toLowerCase()}>${renderInline(inner, lang, relBase, bag)}</${tag.toLowerCase()}>`)
  );
  // Images inline
  s = s.replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, alt, src) => {
    const url = rewriteHref(src, lang, relBase);
    return stash(`<img src="${escapeHtml(url)}" alt="${escapeHtml(alt)}" loading="lazy"/>`);
  });
  // Links (share placeholder bag so [`code`](url) resolves cleanly with zero undefined)
  s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, href) => {
    const url = rewriteHref(href.trim(), lang, relBase);
    const ext = /^https?:/.test(url) ? ' target="_blank" rel="noopener noreferrer"' : "";
    return stash(`<a href="${escapeHtml(url)}"${ext}>${renderInline(label, lang, relBase, bag)}</a>`);
  });

  // Escape remaining raw HTML entities
  s = escapeHtml(s);
  // Bold + italic
  s = s.replace(/\*\*\*([^*]+)\*\*\*/g, "<strong><em>$1</em></strong>");
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");

  if (!isRoot) return s;
  // Iteratively expand nested placeholders from outer to inner
  let prev;
  do {
    prev = s;
    s = s.replace(/\u0001P(\d+)\u0001/g, (_, i) => bag[Number(i)] ?? "");
  } while (s !== prev);
  return s;
}

function renderFigure(src, alt, lang, relBase) {
  const url = rewriteHref(src, lang, relBase);
  const zoomLabel = lang === "zh" ? "点击放大" : "Zoom";
  return `
<figure class="doc-figure">
  <button type="button" class="figure-frame" aria-label="${escapeHtml(alt || zoomLabel)}">
    <img src="${escapeHtml(url)}" alt="${escapeHtml(alt)}" loading="lazy"/>
    <span class="figure-zoom-hint">${iconSvg("expand", 13)} ${zoomLabel}</span>
  </button>
  ${alt ? `<figcaption>${escapeHtml(alt)}</figcaption>` : ""}
</figure>`;
}

function parseMarkdown(mdRaw, lang, relBase) {
  const lines = mdRaw.replace(/\r\n/g, "\n").split("\n");
  const toc = [];
  const seenSlugs = new Set();
  const out = [];
  let title = "";
  let i = 0;

  // Skip leading H1 (rendered in chapter hero) and the GitHub-only top language switcher line
  while (i < lines.length && lines[i].trim() === "") i++;
  if (i < lines.length && /^#\s+/.test(lines[i])) {
    title = lines[i].replace(/^#\s+/, "").trim();
    i++;
  }
  while (i < lines.length) {
    const t = lines[i].trim();
    if (t === "" || t === "---" || (t.includes("README") && (t.includes("English") || t.includes("简体中文")))) {
      i++;
      continue;
    }
    break;
  }

  function isBlockStart(line) {
    const t = line.trim();
    if (!t) return true;
    if (/^(#{1,6})\s+/.test(t)) return true;
    if (/^```/.test(t)) return true;
    if (/^\$\$/.test(t)) return true;
    if (/^---+$/.test(t)) return true;
    if (/^>\s?/.test(t)) return true;
    if (/^[-*]\s+/.test(t)) return true;
    if (/^\d+\.\s+/.test(t)) return true;
    if (/^<p\s+align="center"/i.test(t)) return true;
    if (/^<sub/i.test(t)) return true;
    return false;
  }

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Horizontal rule
    if (/^---+$/.test(trimmed)) {
      out.push("<hr/>");
      i++;
      continue;
    }

    // Centered figure HTML block <p align="center"> ... <img ...> ... </p>
    if (/^<p\s+align="center"/i.test(trimmed)) {
      let block = line;
      while (!/<\/p>/i.test(block) && i + 1 < lines.length) {
        i++;
        block += "\n" + lines[i];
      }
      i++;
      const imgM = block.match(/<img\s+[^>]*src="([^"]+)"[^>]*>/i);
      if (imgM) {
        const altM = block.match(/alt="([^"]*)"/i);
        out.push(renderFigure(imgM[1], altM ? altM[1] : "", lang, relBase));
      } else {
        out.push(block);
      }
      continue;
    }

    // Subscript footnote block
    if (/^<sub\b/i.test(trimmed)) {
      const inner = trimmed.replace(/^<sub[^>]*>/i, "").replace(/<\/sub>$/i, "");
      out.push(`<p class="footnote"><sub>${renderInline(inner, lang, relBase)}</sub></p>`);
      i++;
      continue;
    }

    // Display math $$ ... $$
    if (/^\$\$/.test(trimmed)) {
      let mathLines = [];
      if (trimmed.length > 2 && trimmed.endsWith("$$")) {
        mathLines.push(trimmed.slice(2, -2).trim());
        i++;
      } else {
        const first = trimmed.slice(2).trim();
        if (first) mathLines.push(first);
        i++;
        while (i < lines.length && !lines[i].trim().endsWith("$$")) {
          mathLines.push(lines[i]);
          i++;
        }
        if (i < lines.length) {
          const last = lines[i].trim().slice(0, -2).trim();
          if (last) mathLines.push(last);
          i++;
        }
      }
      out.push(`<div class="math-display">$$\n${escapeHtml(mathLines.join("\n"))}\n$$</div>`);
      continue;
    }

    // Fenced code block or Mermaid diagram
    const fence = trimmed.match(/^```([a-zA-Z0-9_+-]*)/);
    if (fence) {
      const codeLang = fence[1] || "text";
      const buf = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        buf.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      const rawCode = buf.join("\n");
      if (codeLang.toLowerCase() === "mermaid") {
        out.push(`<div class="mermaid-wrap"><div class="mermaid">${escapeHtml(rawCode)}</div></div>`);
      } else {
        const copyLabel = lang === "zh" ? "复制" : "Copy";
        out.push(`
<div class="code-block">
  <div class="code-head">
    <span>${escapeHtml(codeLang)}</span>
    <button type="button" class="copy-btn" aria-label="${copyLabel}">${iconSvg("copy", 13)} <span class="copy-label">${copyLabel}</span></button>
  </div>
  <pre><code>${highlightCode(rawCode, codeLang)}</code></pre>
</div>`);
      }
      continue;
    }

    // Headings
    const hm = trimmed.match(/^(#{1,6})\s+(.+)$/);
    if (hm) {
      const level = hm[1].length;
      const rawHeading = hm[2].trim();
      const id = slugify(rawHeading, seenSlugs);
      const rendered = renderInline(rawHeading, lang, relBase);
      if (level === 2 || level === 3) {
        toc.push({
          level,
          id,
          text: rawHeading.replace(/`([^`]+)`/g, "$1").replace(/\*\*([^*]+)\*\*/g, "$1").replace(/\*([^*]+)\*/g, "$1"),
        });
      }
      const anchor = level >= 2 && level <= 3 ? `<a class="heading-anchor" href="#${id}" aria-label="Link to section">#</a>` : "";
      out.push(`<h${level} id="${id}">${rendered}${anchor}</h${level}>`);
      i++;
      continue;
    }

    // Blockquote (supports nested display math $$...$$ cleanly inside quotes)
    if (/^>\s?/.test(trimmed)) {
      const qLines = [];
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
        qLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i++;
      }
      const blocks = [];
      let qi = 0;
      while (qi < qLines.length) {
        const qt = qLines[qi].trim();
        if (!qt) { qi++; continue; }
        if (/^\$\$/.test(qt)) {
          let mathBuf = [];
          if (qt.length > 2 && qt.endsWith("$$")) {
            mathBuf.push(qt.slice(2, -2).trim());
            qi++;
          } else {
            const first = qt.slice(2).trim();
            if (first) mathBuf.push(first);
            qi++;
            while (qi < qLines.length && !qLines[qi].trim().endsWith("$$")) {
              mathBuf.push(qLines[qi]);
              qi++;
            }
            if (qi < qLines.length) {
              const last = qLines[qi].trim().slice(0, -2).trim();
              if (last) mathBuf.push(last);
              qi++;
            }
          }
          blocks.push(`<div class="math-display">$$\n${escapeHtml(mathBuf.join("\n"))}\n$$</div>`);
          continue;
        }
        const pBuf = [];
        while (qi < qLines.length && qLines[qi].trim() && !/^\$\$/.test(qLines[qi].trim())) {
          pBuf.push(qLines[qi].trim());
          qi++;
        }
        blocks.push(`<p>${renderInline(pBuf.join(" "), lang, relBase)}</p>`);
      }
      out.push(`<blockquote>${blocks.join("\n")}</blockquote>`);
      continue;
    }

    // GFM Table
    if (trimmed.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      const splitRow = (row) => {
        const s = row.trim().replace(/^\|/, "").replace(/\|$/, "");
        const cells = [];
        let cur = "";
        let inCode = false;
        for (let k = 0; k < s.length; k++) {
          const ch = s[k];
          if (ch === "`") inCode = !inCode;
          if (ch === "\\" && s[k + 1] === "|") {
            cur += "|";
            k++;
            continue;
          }
          if (ch === "|" && !inCode) {
            cells.push(cur.trim());
            cur = "";
          } else {
            cur += ch;
          }
        }
        cells.push(cur.trim());
        return cells;
      };
      const headers = splitRow(lines[i]);
      const aligns = splitRow(lines[i + 1]).map((a) => {
        if (a.startsWith(":") && a.endsWith(":")) return "center";
        if (a.endsWith(":")) return "right";
        return "left";
      });
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim().includes("|") && !isBlockStart(lines[i])) {
        rows.push(splitRow(lines[i]));
        i++;
      }
      const thHtml = headers
        .map((h, idx) => `<th style="text-align:${aligns[idx] || "left"}">${renderInline(h, lang, relBase)}</th>`)
        .join("");
      const trHtml = rows
        .map(
          (r) =>
            "<tr>" +
            headers
              .map((_, idx) => `<td style="text-align:${aligns[idx] || "left"}">${renderInline(r[idx] || "", lang, relBase)}</td>`)
              .join("") +
            "</tr>"
        )
        .join("\n");
      out.push(`<div class="table-wrap"><table><thead><tr>${thHtml}</tr></thead><tbody>${trHtml}</tbody></table></div>`);
      continue;
    }

    // Unordered or Ordered List (supports nested sub-bullets via indentation)
    if (/^[-*]\s+/.test(trimmed) || /^\d+\.\s+/.test(trimmed)) {
      const isOrdered = /^\d+\.\s+/.test(trimmed);
      const tag = isOrdered ? "ol" : "ul";
      const items = [];
      while (i < lines.length) {
        const l = lines[i];
        const lt = l.trim();
        if (!lt) break;
        const mTop = isOrdered ? l.match(/^(\d+)\.\s+(.*)$/) : l.match(/^[-*]\s+(.*)$/);
        const mNested = l.match(/^\s{2,}[-*]\s+(.*)$/);
        if (mTop) {
          items.push({ text: isOrdered ? mTop[2] : mTop[1], sub: [] });
          i++;
        } else if (mNested && items.length > 0) {
          items[items.length - 1].sub.push(mNested[1]);
          i++;
        } else if (/^\s{2,}/.test(l) && items.length > 0) {
          items[items.length - 1].text += " " + lt;
          i++;
        } else {
          break;
        }
      }
      const liHtml = items
        .map((it) => {
          const subHtml = it.sub.length
            ? `<ul>${it.sub.map((s) => `<li>${renderInline(s, lang, relBase)}</li>`).join("")}</ul>`
            : "";
          return `<li>${renderInline(it.text, lang, relBase)}${subHtml}</li>`;
        })
        .join("\n");
      out.push(`<${tag}>${liHtml}</${tag}>`);
      continue;
    }

    // Paragraph (may contain standalone image ![...](...))
    const pLines = [];
    while (i < lines.length && !isBlockStart(lines[i])) {
      if (lines[i].trim().includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
        break;
      }
      pLines.push(lines[i].trim());
      i++;
    }
    const pText = pLines.join(" ");
    const soloImg = pText.match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
    if (soloImg) {
      out.push(renderFigure(soloImg[2], soloImg[1], lang, relBase));
    } else {
      out.push(`<p>${renderInline(pText, lang, relBase)}</p>`);
    }
  }

  return { title, html: out.join("\n"), toc };
}

function stripPlainText(md) {
  return md
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/\$\$[\s\S]*?\$\$/g, " ")
    .replace(/\$[^$\n]+\$/g, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/!\[[^\]]*\]\([^)]+\)/g, " ")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/[#>*`|_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function renderSidebar(lang, activeSlug, relBase) {
  const isZh = lang === "zh";
  const overviewLink = `${relBase}${lang}/`;
  const coreItems = CHAPTERS.filter((c) => c.group === "core");
  const pmItems = CHAPTERS.filter((c) => c.group === "postmortem");

  const renderLink = (c) => {
    const meta = isZh ? c.zh : c.en;
    const active = activeSlug === c.slug ? " active" : "";
    return `<li><a class="nav-link${active}" href="${relBase}${lang}/${c.slug}/">${iconSvg(c.icon, 16)}<span class="nav-num">${c.num}</span><span>${escapeHtml(meta.short)}</span></a></li>`;
  };

  return `
<aside class="sidebar" id="sidebar" aria-label="${isZh ? "文档导航" : "Documentation navigation"}">
  <div class="nav-group">
    <div class="nav-group-title">${isZh ? "工程专著总览" : "Monograph"}</div>
    <ul class="nav-list">
      <li><a class="nav-link${activeSlug === "home" ? " active" : ""}" href="${overviewLink}">${iconSvg("compass", 16)}<span>${isZh ? "全链路总览与路径" : "Overview & Path"}</span></a></li>
    </ul>
  </div>
  <div class="nav-group">
    <div class="nav-group-title">${isZh ? "七阶段完整实现手册" : "7-Stage Lifecycle Manual"}</div>
    <ul class="nav-list">
      ${coreItems.map(renderLink).join("\n      ")}
    </ul>
  </div>
  <div class="nav-group">
    <div class="nav-group-title">${isZh ? "实战攻坚与排雷" : "Engineering Postmortems"}</div>
    <ul class="nav-list">
      ${pmItems.map(renderLink).join("\n      ")}
    </ul>
  </div>
</aside>`;
}

function renderShell({ lang, activeSlug, pageTitle, description, relBase, switchHref, bodyHtml, tocHtml, hasMath, hasMermaid, isHome }) {
  const isZh = lang === "zh";
  const htmlLang = isZh ? "zh-CN" : "en";
  const targetLangCode = isZh ? "en" : "zh-CN";
  const searchPlaceholder = isZh ? "搜索章节、算子、报错或配置..." : "Search chapters, kernels, fixes, configs...";
  const searchBtnText = isZh ? "搜索文档" : "Search docs";

  // Theme bootstrap runs synchronously before first paint (zero flash)
  const headScript = `<script>
(function(){
  try {
    var q = new URLSearchParams(window.location.search).get('theme');
    var saved = localStorage.getItem('flint-theme');
    var theme = (q === 'dark' || q === 'light') ? q : (saved || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
    document.documentElement.setAttribute('data-theme', theme);
  } catch (e) {}
})();
</script>`;

  const mathAssets = hasMath
    ? `<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous" onload="window.__flintTryMath&&window.__flintTryMath()"></script>`
    : "";

  const mermaidScript = hasMermaid
    ? `<script async src="https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js" crossorigin="anonymous" onload="window.__flintTryMermaid&&window.__flintTryMermaid()"></script>`
    : "";

  return `<!DOCTYPE html>
<html lang="${htmlLang}" data-theme="light">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>${escapeHtml(pageTitle)} | FlintLM</title>
  <meta name="description" content="${escapeHtml(description)}"/>
  <link rel="icon" type="image/svg+xml" href="${relBase}assets/flintlm-mark.svg"/>
  ${headScript}
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
  <link href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Source+Sans+3:ital,wght@0,400;0,600;0,700;1,400&family=Source+Serif+4:ital,opsz,wght@0,8..60,600;0,8..60,700;1,8..60,400&display=swap" rel="stylesheet"/>
  <link rel="stylesheet" href="${relBase}assets/style.css"/>
  ${mathAssets}
  ${mermaidScript}
</head>
<body>
  <div class="read-progress" id="read-progress" aria-hidden="true"></div>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="topbar-left">
        <button type="button" class="icon-btn menu-btn" id="menu-toggle" aria-label="${isZh ? "打开导航菜单" : "Open navigation"}" aria-expanded="false">
          ${iconSvg("menu", 20)}
        </button>
        <a class="brand-link" href="${relBase}${lang}/">
          <svg class="brand-mark" width="24" height="24" viewBox="0 0 64 64" aria-hidden="true">
            <polygon points="8,58 8,16 20,6 40,6 31,17 20,17 20,29 36,29 27,40 20,40 20,58" fill="var(--ink-primary)"/>
            <polygon points="8,16 20,6 20,17 8,21" fill="var(--ink-muted)" opacity="0.45"/>
            <polygon points="27,58 43,36 56,36 44,58" fill="var(--ink-muted)" opacity="0.72"/>
            <path d="M 48,4 L 50.8,12.2 L 59,15 L 50.8,17.8 L 48,26 L 45.2,17.8 L 37,15 L 45.2,12.2 Z" fill="var(--accent)"/>
          </svg>
          <span class="brand-name">Flint<span class="lm">LM</span></span>
          <span class="brand-tag">${isZh ? "纯 C++20 / CUDA 工程手册" : "Pure C++20 / CUDA Monograph"}</span>
        </a>
      </div>
      <div class="topbar-actions">
        <button type="button" class="search-trigger" id="search-trigger" aria-label="${searchBtnText}">
          ${iconSvg("search", 16)}
          <span>${searchBtnText}</span>
          <kbd>⌘K</kbd>
        </button>
        <a class="icon-btn" id="lang-switch" data-target-lang="${targetLangCode}" href="${switchHref}" title="${isZh ? "Switch to English" : "切换为简体中文"}" aria-label="${isZh ? "Switch to English" : "切换为简体中文"}">
          ${iconSvg("translate", 18)}
        </a>
        <button type="button" class="icon-btn" id="theme-toggle" aria-label="${isZh ? "切换明暗主题" : "Toggle color theme"}">
          <span class="theme-icon-moon">${iconSvg("moon", 18)}</span>
          <span class="theme-icon-sun">${iconSvg("sun", 18)}</span>
        </button>
        <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener noreferrer" aria-label="GitHub repository">
          ${iconSvg("github", 19)}
        </a>
      </div>
    </div>
  </header>

  <div class="drawer-backdrop" id="drawer-backdrop"></div>

  <div class="shell${isHome ? " is-home" : ""}">
    ${renderSidebar(lang, activeSlug, relBase)}
    <main class="main-col">
      ${bodyHtml}
    </main>
    ${isHome ? "" : tocHtml}
  </div>

  <!-- Search Modal -->
  <div class="modal-overlay" id="search-modal" role="dialog" aria-modal="true" aria-label="${searchBtnText}">
    <div class="search-dialog">
      <div class="search-input-row">
        ${iconSvg("search", 18)}
        <input type="search" id="search-input" placeholder="${escapeHtml(searchPlaceholder)}" autocomplete="off"/>
        <button type="button" class="icon-btn" onclick="document.getElementById('search-modal').classList.remove('open')" aria-label="${isZh ? "关闭" : "Close"}">
          ${iconSvg("close", 16)}
        </button>
      </div>
      <div class="search-results" id="search-results"></div>
    </div>
  </div>

  <!-- Figure Lightbox -->
  <div class="lightbox" id="lightbox" role="dialog" aria-modal="true" aria-label="${isZh ? "图表放大预览" : "Figure zoom viewer"}">
    <div class="lightbox-bar">
      <div class="lightbox-caption" id="lightbox-caption"></div>
      <button type="button" class="lightbox-close" id="lightbox-close" aria-label="${isZh ? "关闭大图" : "Close figure"}">
        ${iconSvg("close", 20)}
      </button>
    </div>
    <div class="lightbox-stage" id="lightbox-stage">
      <img id="lightbox-img" src="" alt=""/>
    </div>
  </div>

  <script>window.FLINT_SITE = { base: ${JSON.stringify(relBase)}, lang: ${JSON.stringify(htmlLang)} };</script>
  <script src="${relBase}assets/app.js"></script>
</body>
</html>`;
}

function renderHomeBody(lang, relBase) {
  const isZh = lang === "zh";

  const metrics = isZh
    ? [
        { val: "0% Python", lbl: "单原生二进制 ./build/flint，仅依赖 g++、nvcc 与 cublasLt" },
        { val: "192.6 TF", lbl: "手写 FlashAttention-2 v3 PTX 前向算力，三连 Sanitizer 0 错误" },
        { val: "89.7K tok/s", lbl: "Flint-320M 选择性重计算稳态吞吐，显存死锁 12.28 GiB" },
        { val: "2,057 tok/s", lbl: "W4A16 单流 CUDA Graph 解码，320M 同口实测 755–787 tok/s" },
      ]
    : [
        { val: "0% Python", lbl: "Single native binary ./build/flint built with g++, nvcc, and cublasLt" },
        { val: "192.6 TF", lbl: "Hand-written FlashAttention-2 v3 PTX forward with 0 sanitizer errors" },
        { val: "89.7K tok/s", lbl: "Flint-320M selective checkpointing throughput inside 12.28 GiB VRAM" },
        { val: "2,057 tok/s", lbl: "W4A16 single-stream CUDA Graph decode (755–787 tok/s on 320M)" },
      ];

  const rowsHtml = CHAPTERS.map((c) => {
    const meta = isZh ? c.zh : c.en;
    return `
      <a class="chapter-row" href="${relBase}${lang}/${c.slug}/">
        <span class="ch-idx">${c.num}</span>
        <span class="ch-name">${escapeHtml(meta.title)}</span>
        <span class="ch-desc">${escapeHtml(meta.summary)}</span>
        <span class="ch-arrow">${iconSvg("arrowRight", 16)}</span>
      </a>`;
  }).join("");

  const reproCode = `git clone https://github.com/kittors/flint-lm.git && cd flint-lm
make -j$(nproc)
make test-m0 && make tests && make benchmarks
./build/flint check-gpu --config configs/vram_16g.conf --simulate-alloc-mb 12288`;

  const copyLbl = isZh ? "复制" : "Copy";

  return `
<div class="home-wrap">
  <section class="hero-monograph">
    <div class="hero-eyebrow">${iconSvg("shield", 14)} ${isZh ? "开源系统工程专著 · RTX PRO 6000 15 GiB 共享卡实测" : "Open Systems Monograph · Verified under a 15 GiB Shared-GPU Cap"}</div>
    <div class="hero-logo-wrap">
      <img class="logo-light" src="${relBase}assets/flintlm-logo-light.svg" alt="FlintLM" width="270" height="85"/>
      <img class="logo-dark"  src="${relBase}assets/flintlm-logo-dark.svg"  alt="FlintLM" width="270" height="85"/>
    </div>
    <h1 class="hero-headline">${
      isZh
        ? "不依赖一行 Python，从零用纯 C++20 和 CUDA 走完文本大模型的全部工程阶段。"
        : "Build a bilingual language model from raw Parquet shards to CUDA Graph serving in pure C++20 and CUDA."
    }</h1>
    <p class="hero-lead">${
      isZh
        ? "这本在线手册完整记录了 FlintLM（Flint-125M 与 Flint-320M）从 24 核数据清洗、32K BPE 训练、Blackwell 手写算子、BF16 预训练与退火、SFT/DPO 对齐，到 W4A16 量化 HTTP 服务和同体量评测的每一处代码决策、真实曲线和踩坑排雷过程。"
        : "Every chapter documents exact binary formats, CUDA kernel rewrites, training logs, DPO failure diagnoses, quantization fidelity, and one-command reproduction paths verified on real hardware."
    }</p>
    <div class="hero-actions">
      <a class="btn-primary" href="${relBase}${lang}/01-architecture/">
        ${iconSvg("book", 17)}
        <span>${isZh ? "从第 01 章开始阅读" : "Start Chapter 01"}</span>
      </a>
      <a class="btn-quiet" href="${relBase}${lang}/08-engineering-postmortems/">
        ${iconSvg("wrench", 17)}
        <span>${isZh ? "直看 7 大踩坑与解法" : "Read 7 Hard Postmortems"}</span>
      </a>
    </div>
  </section>

  <section class="metrics-ledger" aria-label="${isZh ? "实测核心指标" : "Verified metrics"}">
    ${metrics
      .map(
        (m) => `
    <div class="metric-cell">
      <div class="metric-val">${escapeHtml(m.val)}</div>
      <div class="metric-lbl">${escapeHtml(m.lbl)}</div>
    </div>`
      )
      .join("")}
  </section>

  ${renderFigure(
    "../assets/lifecycle_overview.svg",
    isZh
      ? "图 1：FlintLM 七阶段纯 C++20/CUDA 全生命周期系统架构与零拷贝二进制交接契约（点击可全屏放大）"
      : "Figure 1: FlintLM 7-stage pure C++20/CUDA lifecycle and zero-copy binary contracts (click to zoom)",
    lang,
    relBase
  )}

  <div class="section-hd">
    <h2>${isZh ? "完整章节与实现路径" : "Chapters and Engineering Path"}</h2>
    <span>${isZh ? "共 8 章 · 中英镜像 · 全实测数据" : "8 Chapters · Mirrored EN/ZH · Real Logs"}</span>
  </div>
  <nav class="chapter-ledger" aria-label="${isZh ? "章节目录" : "Chapters"}">
    ${rowsHtml}
  </nav>

  <div class="section-hd">
    <h2>${isZh ? "演进路线与吞吐三连跳" : "Throughput Scaling and Bug Resolution Path"}</h2>
    <span>${isZh ? "28.0K → 57.3K → 89.7K tok/s" : "28.0K to 89.7K tok/s"}</span>
  </div>
  ${renderFigure(
    "../assets/evolution_roadmap.svg",
    isZh
      ? "图 9：Flint-320M 从 FA-2 v1 到 v3 + 选择性激活重计算的吞吐演进，以及五阶段关键根因修复路径"
      : "Figure 9: Flint-320M throughput scaling across FA-2 v1 to v3 plus selective checkpointing, and the five-stage fix path",
    lang,
    relBase
  )}

  <div class="section-hd">
    <h2>${isZh ? "三步在本地显卡复刻" : "Reproduce on Any NVIDIA GPU (8 GB to 96 GB)"}</h2>
    <span>${isZh ? "零 Python 依赖 · 自动探测 SM 架构" : "Zero Python · Auto SM Detection"}</span>
  </div>
  <div class="code-block">
    <div class="code-head">
      <span>bash</span>
      <button type="button" class="copy-btn" aria-label="${copyLbl}">${iconSvg("copy", 13)} <span class="copy-label">${copyLbl}</span></button>
    </div>
    <pre><code>${highlightCode(reproCode, "bash")}</code></pre>
  </div>
</div>`;
}

function build() {
  fs.rmSync(DIST, { recursive: true, force: true });
  fs.mkdirSync(path.join(DIST, "assets"), { recursive: true });

  // 1. Copy static website assets & all academic docs/assets/*.svg
  for (const file of fs.readdirSync(SITE_ASSETS)) {
    fs.copyFileSync(path.join(SITE_ASSETS, file), path.join(DIST, "assets", file));
  }
  for (const file of fs.readdirSync(DOCS_ASSETS)) {
    if (/\.(svg|png|jpg|jpeg|webp)$/i.test(file)) {
      fs.copyFileSync(path.join(DOCS_ASSETS, file), path.join(DIST, "assets", file));
    }
  }
  fs.writeFileSync(path.join(DIST, ".nojekyll"), "");

  const searchIndex = [];

  // 2. Build bilingual Home pages + Chapter pages
  for (const lang of ["zh", "en"]) {
    const isZh = lang === "zh";
    const otherLang = isZh ? "en" : "zh";
    const docsDir = isZh ? DOCS_ZH : DOCS_EN;
    const htmlLang = isZh ? "zh-CN" : "en";

    // Home page
    const homeDir = path.join(DIST, lang);
    fs.mkdirSync(homeDir, { recursive: true });
    const homeHtml = renderShell({
      lang,
      activeSlug: "home",
      pageTitle: isZh ? "纯 C++20/CUDA 大模型全生命周期工程手册" : "Pure C++20/CUDA Full-Lifecycle LLM Manual",
      description: isZh
        ? "FlintLM 纯 C++20 与原生 CUDA 大语言模型全生命周期开源文档：数据清洗、BPE、Blackwell 算子、预训练、SFT/DPO、量化推理与攻坚排雷。"
        : "FlintLM pure C++20 and native CUDA full-lifecycle LLM documentation: data pipeline, BPE, Blackwell kernels, pretraining, SFT/DPO, quantized inference, and postmortems.",
      relBase: "../",
      switchHref: `../${otherLang}/`,
      bodyHtml: renderHomeBody(lang, "../"),
      tocHtml: "",
      hasMath: false,
      hasMermaid: false,
      isHome: true,
    });
    fs.writeFileSync(path.join(homeDir, "index.html"), homeHtml, "utf-8");

    searchIndex.push({
      lang: htmlLang,
      url: `${lang}/`,
      kicker: isZh ? "总览" : "Overview",
      title: isZh ? "FlintLM 全链路总览与快速复刻" : "FlintLM Overview and Quickstart",
      summary: isZh
        ? "纯 C++20 / CUDA 零 Python 实现文本大模型全生命周期，含实测指标、架构图与 8 章实现路径。"
        : "Pure C++20 and CUDA full-lifecycle LLM overview with verified metrics, architecture figures, and 8-chapter path.",
      body: isZh
        ? "FlintLM 125M 320M 纯 C++20 CUDA Blackwell 15 GiB MemoryArena NVML 礼让 192.6 TF 89.7K tok/s 2057 tok/s 复刻"
        : "FlintLM 125M 320M pure C++20 CUDA Blackwell 15 GiB MemoryArena NVML 192.6 TF 89.7K tok/s 2057 tok/s reproduce",
    });

    // Chapters 01..08
    CHAPTERS.forEach((ch, idx) => {
      const mdPath = path.join(docsDir, `${ch.slug}.md`);
      if (!fs.existsSync(mdPath)) {
        console.warn(`[warn] Missing ${mdPath}, skipping.`);
        return;
      }
      const mdRaw = fs.readFileSync(mdPath, "utf-8");
      const relBase = "../../";
      const parsed = parseMarkdown(mdRaw, lang, relBase);
      const meta = isZh ? ch.zh : ch.en;
      const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
      const next = idx + 1 < CHAPTERS.length ? CHAPTERS[idx + 1] : null;
      const ghSrc = `${REPO_URL}/blob/main/docs/${isZh ? "zh-CN" : "en"}/${ch.slug}.md`;

      const pagerHtml = `
<nav class="pager" aria-label="${isZh ? "章节翻页" : "Chapter navigation"}">
  ${
    prev
      ? `<a class="pager-link prev" href="${relBase}${lang}/${prev.slug}/">
    <span class="pager-dir">${iconSvg("arrowLeft", 14)} ${isZh ? "上一章" : "Previous"}</span>
    <span class="pager-title">${prev.num}. ${escapeHtml((isZh ? prev.zh : prev.en).short)}</span>
  </a>`
      : `<span></span>`
  }
  ${
    next
      ? `<a class="pager-link next" href="${relBase}${lang}/${next.slug}/">
    <span class="pager-dir">${isZh ? "下一章" : "Next"} ${iconSvg("arrowRight", 14)}</span>
    <span class="pager-title">${next.num}. ${escapeHtml((isZh ? next.zh : next.en).short)}</span>
  </a>`
      : ""
  }
</nav>`;

      const articleHtml = `
<article class="article-wrap prose">
  <div class="doc-kicker">
    <span class="ch-label">${isZh ? `第 ${ch.num} 章` : `Chapter ${ch.num}`}</span>
    <a href="${ghSrc}" target="_blank" rel="noopener noreferrer">${isZh ? "查看 GitHub 原文档" : "View source on GitHub"} ${iconSvg("arrowUpRight", 13)}</a>
  </div>
  <h1>${escapeHtml(parsed.title || meta.title)}</h1>
  ${parsed.html}
  ${pagerHtml}
</article>`;

      const tocHtml = `
<aside class="toc-rail" aria-label="${isZh ? "本页目录" : "On this page"}">
  <div class="toc-heading">${isZh ? "本页目录" : "On this page"}</div>
  <div class="toc-scroll" id="toc-scroll">
    <ul class="toc-list">
      ${parsed.toc
        .map((item) => `<li class="toc-l${item.level}"><a href="#${item.id}">${escapeHtml(item.text)}</a></li>`)
        .join("\n      ")}
    </ul>
  </div>
  <div class="toc-meta">
    <a href="${ghSrc}" target="_blank" rel="noopener noreferrer">${iconSvg("github", 14)} <span>${isZh ? "在 GitHub 查看源码" : "View Markdown on GitHub"}</span></a>
    <a href="${relBase}${otherLang}/${ch.slug}/">${iconSvg("translate", 14)} <span>${isZh ? "Read in English" : "切换为简体中文"}</span></a>
  </div>
</aside>`;

      const hasMath = /\$[^\n$]+\$|\$\$/.test(mdRaw);
      const hasMermaid = /```mermaid/.test(mdRaw);

      const pageHtml = renderShell({
        lang,
        activeSlug: ch.slug,
        pageTitle: `${ch.num}. ${meta.short}`,
        description: meta.summary,
        relBase,
        switchHref: `${relBase}${otherLang}/${ch.slug}/`,
        bodyHtml: articleHtml,
        tocHtml,
        hasMath,
        hasMermaid,
        isHome: false,
      });

      const outDir = path.join(DIST, lang, ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, "index.html"), pageHtml, "utf-8");

      searchIndex.push({
        lang: htmlLang,
        url: `${lang}/${ch.slug}/`,
        kicker: isZh ? `第 ${ch.num} 章` : `Chapter ${ch.num}`,
        title: parsed.title || meta.title,
        summary: meta.summary,
        body: stripPlainText(mdRaw).slice(0, 6000),
      });
    });
  }

  // 3. Write search index
  fs.writeFileSync(path.join(DIST, "assets", "search-index.json"), JSON.stringify(searchIndex), "utf-8");

  // 4. Root smart language-detecting index.html (with clean noscript fallback)
  const rootRedirect = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>FlintLM Documentation</title>
  <link rel="icon" type="image/svg+xml" href="./assets/flintlm-mark.svg"/>
  <script>
    (function () {
      var target = "en/";
      try {
        var saved = localStorage.getItem("flint-lang");
        if (saved === "zh-CN" || saved === "zh") target = "zh/";
        else if (saved === "en") target = "en/";
        else if ((navigator.language || "").toLowerCase().startsWith("zh")) target = "zh/";
      } catch (e) {}
      window.location.replace("./" + target);
    })();
  </script>
  <noscript><meta http-equiv="refresh" content="0;url=./en/"/></noscript>
  <style>
    body { font-family: -apple-system, 'PingFang SC', sans-serif; display: grid; place-items: center; min-height: 100vh; margin: 0; background: #FCFBF9; color: #16191D; }
    a { color: #B83B17; margin: 0 10px; font-weight: 600; text-decoration: none; }
  </style>
</head>
<body>
  <div>
    <p>Redirecting to FlintLM Documentation...</p>
    <p><a href="./zh/">简体中文文档</a> · <a href="./en/">English Documentation</a></p>
  </div>
</body>
</html>`;
  fs.writeFileSync(path.join(DIST, "index.html"), rootRedirect, "utf-8");

  console.log(`Built FlintLM docs site into ${DIST} (${searchIndex.length} indexed pages).`);
}

build();
