(() => {
  const root = document.documentElement;
  const cfg = window.FLINT_SITE || { base: "./", lang: "en" };

  // 1. Theme toggle (persisted, zero flash synced with inline head script)
  const themeBtn = document.getElementById("theme-toggle");
  function applyTheme(next) {
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("flint-theme", next); } catch (_) {}
    renderMermaidForTheme(next);
  }
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const cur = root.getAttribute("data-theme") === "dark" ? "dark" : "light";
      applyTheme(cur === "dark" ? "light" : "dark");
    });
  }

  // Remember language preference when user switches language
  const langBtn = document.getElementById("lang-switch");
  if (langBtn) {
    langBtn.addEventListener("click", () => {
      const target = langBtn.getAttribute("data-target-lang");
      try { if (target) localStorage.setItem("flint-lang", target); } catch (_) {}
    });
  }

  // 2. Mobile drawer
  const menuBtn = document.getElementById("menu-toggle");
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("drawer-backdrop");
  function closeDrawer() {
    if (sidebar) sidebar.classList.remove("open");
    if (backdrop) backdrop.classList.remove("open");
    if (menuBtn) menuBtn.setAttribute("aria-expanded", "false");
  }
  if (menuBtn && sidebar && backdrop) {
    menuBtn.addEventListener("click", () => {
      const open = sidebar.classList.toggle("open");
      backdrop.classList.toggle("open", open);
      menuBtn.setAttribute("aria-expanded", String(open));
    });
    backdrop.addEventListener("click", closeDrawer);
  }

  // 3. Reading progress bar + active TOC highlight + smooth TOC auto-scroll into viewport
  const progressBar = document.getElementById("read-progress");
  const tocScroll = document.getElementById("toc-scroll");
  const tocLinks = Array.from(document.querySelectorAll(".toc-list a"));
  const headings = tocLinks
    .map((a) => {
      const id = a.getAttribute("href")?.slice(1);
      return id ? { a, el: document.getElementById(id) } : null;
    })
    .filter((item) => item && item.el);

  let lastActiveToc = null;
  let tocSettleTimer = null;
  function updateVerticalFade(el) {
    if (!el) return;
    const overflow = el.scrollHeight - el.clientHeight;
    if (overflow <= 2) {
      el.classList.remove("vscroll-fade-top", "vscroll-fade-bottom", "vscroll-fade-both");
      return;
    }
    const canTop = el.scrollTop > 2;
    const canBot = el.scrollTop + el.clientHeight < el.scrollHeight - 2;
    el.classList.toggle("vscroll-fade-both", canTop && canBot);
    el.classList.toggle("vscroll-fade-top", canTop && !canBot);
    el.classList.toggle("vscroll-fade-bottom", !canTop && canBot);
  }

  function keepTocItemVisible(linkEl) {
    if (!tocScroll || !linkEl) return;
    const maxScroll = Math.max(0, tocScroll.scrollHeight - tocScroll.clientHeight);
    if (maxScroll <= 2) return;
    const cRect = tocScroll.getBoundingClientRect();
    const aRect = linkEl.getBoundingClientRect();
    const margin = 56;
    if (aRect.top < cRect.top + margin || aRect.bottom > cRect.bottom - margin) {
      const delta = (aRect.top + aRect.height / 2) - (cRect.top + cRect.height / 2);
      const target = Math.max(0, Math.min(maxScroll, tocScroll.scrollTop + delta));
      tocScroll.scrollTo({
        top: target,
        behavior: "smooth",
      });
    }
  }

  if (tocScroll) {
    tocScroll.addEventListener("scroll", () => updateVerticalFade(tocScroll), { passive: true });
    updateVerticalFade(tocScroll);
  }

  function onScroll() {
    const docEl = document.documentElement;
    const max = docEl.scrollHeight - window.innerHeight;
    if (progressBar) {
      const pct = max > 0 ? Math.min(100, Math.max(0, (window.scrollY / max) * 100)) : 0;
      progressBar.style.width = pct.toFixed(1) + "%";
    }
    if (headings.length) {
      let active = headings[0];
      if (max > 0 && window.scrollY >= max - 4) {
        active = headings[headings.length - 1];
      } else {
        for (const h of headings) {
          if (h.el.getBoundingClientRect().top <= 120) active = h;
        }
      }
      for (const h of headings) {
        h.a.classList.toggle("active", h === active);
      }
      if (active.a !== lastActiveToc) {
        lastActiveToc = active.a;
        keepTocItemVisible(active.a);
      }
      if (tocSettleTimer) clearTimeout(tocSettleTimer);
      tocSettleTimer = setTimeout(() => {
        if (lastActiveToc) keepTocItemVisible(lastActiveToc);
        updateVerticalFade(tocScroll);
      }, 120);
    }
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // 4. Copy code button
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pre = btn.closest(".code-block")?.querySelector("pre");
      if (!pre) return;
      try {
        await navigator.clipboard.writeText(pre.innerText);
        const label = btn.querySelector(".copy-label");
        const prev = label ? label.textContent : "";
        btn.classList.add("copied");
        if (label) label.textContent = cfg.lang === "zh-CN" ? "已复制" : "Copied";
        setTimeout(() => {
          btn.classList.remove("copied");
          if (label) label.textContent = prev;
        }, 1600);
      } catch (_) {}
    });
  });

  // 5. Academic SVG figure Lightbox
  const lightbox = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-caption");
  const lbClose = document.getElementById("lightbox-close");

  function closeLightbox() {
    if (lightbox) lightbox.classList.remove("open");
  }
  document.querySelectorAll(".figure-frame").forEach((frame) => {
    frame.addEventListener("click", () => {
      const img = frame.querySelector("img");
      if (!img || !lightbox || !lbImg) return;
      lbImg.src = img.currentSrc || img.src;
      lbImg.alt = img.alt || "";
      if (lbCap) {
        const cap = frame.closest("figure")?.querySelector("figcaption")?.textContent || img.alt || "";
        lbCap.textContent = cap;
      }
      lightbox.classList.add("open");
    });
  });
  if (lbClose) lbClose.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox || e.target.id === "lightbox-stage") closeLightbox();
    });
  }

  // 6. Instant full-text search modal (Cmd/Ctrl + K or /)
  const searchOverlay = document.getElementById("search-modal");
  const searchInput = document.getElementById("search-input");
  const searchResults = document.getElementById("search-results");
  const searchBtn = document.getElementById("search-trigger");
  let searchIndex = null;
  let selectedIdx = 0;

  async function ensureIndex() {
    if (searchIndex) return searchIndex;
    try {
      const res = await fetch(cfg.base + "assets/search-index.json");
      searchIndex = await res.json();
    } catch (_) {
      searchIndex = [];
    }
    return searchIndex;
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function highlight(text, q) {
    const safe = escapeHtml(text);
    const escaped = q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    return safe.replace(new RegExp(`(${escaped})`, "gi"), "<mark>$1</mark>");
  }

  function renderResults(q) {
    if (!searchResults) return;
    const query = (q || "").trim().toLowerCase();
    const pool = (searchIndex || []).filter((doc) => doc.lang === cfg.lang);
    let matches = [];
    if (!query) {
      matches = pool.slice(0, 8).map((doc) => ({ doc, snippet: doc.summary }));
    } else {
      for (const doc of pool) {
        const hayTitle = doc.title.toLowerCase();
        const hayBody = doc.body.toLowerCase();
        const tIdx = hayTitle.indexOf(query);
        const bIdx = hayBody.indexOf(query);
        if (tIdx !== -1 || bIdx !== -1) {
          let snippet = doc.summary;
          if (bIdx !== -1) {
            const start = Math.max(0, bIdx - 48);
            const end = Math.min(doc.body.length, bIdx + query.length + 96);
            snippet = (start > 0 ? "..." : "") + doc.body.slice(start, end) + (end < doc.body.length ? "..." : "");
          }
          matches.push({ doc, score: tIdx !== -1 ? 2 : 1, snippet });
        }
      }
      matches.sort((a, b) => b.score - a.score);
      matches = matches.slice(0, 10);
    }
    selectedIdx = 0;
    if (!matches.length) {
      searchResults.innerHTML = `<div class="search-empty">${cfg.lang === "zh-CN" ? "未找到匹配内容" : "No matching sections found"}</div>`;
      return;
    }
    searchResults.innerHTML = matches
      .map(
        (m, i) => `
      <a class="search-item${i === 0 ? " selected" : ""}" href="${cfg.base}${m.doc.url}">
        <div class="search-item-meta">${escapeHtml(m.doc.kicker)}</div>
        <div class="search-item-title">${query ? highlight(m.doc.title, query) : escapeHtml(m.doc.title)}</div>
        <div class="search-item-snippet">${query ? highlight(m.snippet, query) : escapeHtml(m.snippet)}</div>
      </a>`
      )
      .join("");
  }

  async function openSearch() {
    if (!searchOverlay || !searchInput) return;
    searchOverlay.classList.add("open");
    await ensureIndex();
    renderResults(searchInput.value);
    setTimeout(() => searchInput.focus(), 20);
  }

  function closeSearch() {
    if (searchOverlay) searchOverlay.classList.remove("open");
  }

  if (searchBtn) searchBtn.addEventListener("click", openSearch);
  if (searchOverlay) {
    searchOverlay.addEventListener("click", (e) => {
      if (e.target === searchOverlay) closeSearch();
    });
  }
  if (searchInput) {
    searchInput.addEventListener("input", () => renderResults(searchInput.value));
    searchInput.addEventListener("keydown", (e) => {
      const items = Array.from(searchResults?.querySelectorAll(".search-item") || []);
      if (!items.length) return;
      if (e.key === "ArrowDown") {
        e.preventDefault();
        selectedIdx = (selectedIdx + 1) % items.length;
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        selectedIdx = (selectedIdx - 1 + items.length) % items.length;
      } else if (e.key === "Enter") {
        e.preventDefault();
        items[selectedIdx]?.click();
        return;
      } else {
        return;
      }
      items.forEach((el, i) => el.classList.toggle("selected", i === selectedIdx));
      items[selectedIdx]?.scrollIntoView({ block: "nearest" });
    });
  }

  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (searchOverlay?.classList.contains("open")) closeSearch();
      else openSearch();
    } else if (e.key === "/" && !["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName || "")) {
      e.preventDefault();
      openSearch();
    } else if (e.key === "Escape") {
      closeSearch();
      closeLightbox();
      closeDrawer();
    }
  });

  // 7. Dynamic left/right edge fade masks for all horizontally scrollable elements
  const fadeTargets = new Set();
  function updateFade(el) {
    const overflow = el.scrollWidth - el.clientWidth;
    if (overflow <= 2) {
      el.classList.remove("scroll-fade-left", "scroll-fade-right", "scroll-fade-both");
      return;
    }
    const canLeft = el.scrollLeft > 2;
    const canRight = el.scrollLeft + el.clientWidth < el.scrollWidth - 2;
    el.classList.toggle("scroll-fade-both", canLeft && canRight);
    el.classList.toggle("scroll-fade-left", canLeft && !canRight);
    el.classList.toggle("scroll-fade-right", !canLeft && canRight);
  }

  const ro = typeof ResizeObserver !== "undefined"
    ? new ResizeObserver((entries) => {
        for (const entry of entries) updateFade(entry.target);
      })
    : null;

  function registerScrollFades() {
    const els = document.querySelectorAll(".table-wrap, .math-display, .mermaid-wrap, .code-block pre");
    els.forEach((el) => {
      if (!fadeTargets.has(el)) {
        fadeTargets.add(el);
        el.addEventListener("scroll", () => updateFade(el), { passive: true });
        if (ro) ro.observe(el);
      }
      updateFade(el);
    });
    // Also cover any standalone .katex-display not wrapped in .math-display
    document.querySelectorAll(".prose .katex-display").forEach((kd) => {
      if (kd.closest(".math-display")) return;
      if (!fadeTargets.has(kd)) {
        fadeTargets.add(kd);
        kd.addEventListener("scroll", () => updateFade(kd), { passive: true });
        if (ro) ro.observe(kd);
      }
      updateFade(kd);
    });
  }
  window.addEventListener("resize", () => {
    fadeTargets.forEach(updateFade);
    updateVerticalFade(tocScroll);
  }, { passive: true });

  // Ensure active sidebar item stays inside sidebar viewport on load
  const activeNav = sidebar?.querySelector(".nav-link.active");
  if (sidebar && activeNav) {
    const sRect = sidebar.getBoundingClientRect();
    const nRect = activeNav.getBoundingClientRect();
    if (nRect.top < sRect.top + 32 || nRect.bottom > sRect.bottom - 32) {
      sidebar.scrollTop += (nRect.top + nRect.height / 2) - (sRect.top + sRect.height / 2);
    }
  }

  // 8. Async non-blocking Mermaid & KaTeX hooks
  const mermaidSources = Array.from(document.querySelectorAll(".mermaid")).map((el) => ({
    el,
    code: el.textContent || "",
  }));

  function renderMermaidForTheme(theme) {
    if (!mermaidSources.length || !window.mermaid) return;
    const isDark = theme === "dark";
    window.mermaid.initialize({
      startOnLoad: false,
      securityLevel: "loose",
      theme: "base",
      flowchart: {
        useMaxWidth: true,
        htmlLabels: true,
        curve: "basis",
        padding: 18,
        nodeSpacing: 36,
        rankSpacing: 44,
        diagramPadding: 14,
      },
      themeVariables: isDark
        ? {
            background: "#161B24",
            primaryColor: "#1D2432",
            primaryTextColor: "#EEF2F6",
            primaryBorderColor: "#5C6F8C",
            lineColor: "#8B9BB2",
            secondaryColor: "#291D1A",
            tertiaryColor: "#16261E",
            edgeLabelBackground: "#161B24",
            clusterBkg: "#121720",
            clusterBorder: "#344156",
            fontFamily: "'Source Sans 3', -apple-system, 'PingFang SC', 'Noto Sans SC', sans-serif",
            fontSize: "13px",
          }
        : {
            background: "#F5F2EC",
            primaryColor: "#FFFFFF",
            primaryTextColor: "#16191D",
            primaryBorderColor: "#1F4E79",
            lineColor: "#4B5563",
            secondaryColor: "#FDF3EF",
            tertiaryColor: "#EFF7F2",
            edgeLabelBackground: "#F5F2EC",
            clusterBkg: "#FAF8F4",
            clusterBorder: "#D5CFC4",
            fontFamily: "'Source Sans 3', -apple-system, 'PingFang SC', 'Noto Sans SC', sans-serif",
            fontSize: "13px",
          },
      themeCSS: `
        .node rect, .node polygon { rx: 4px; ry: 4px; stroke-width: 1.3px; }
        .edgeLabel rect { rx: 3px; ry: 3px; opacity: 0.96; }
        .nodeLabel, .edgeLabel { padding: 2px 4px; }
      `,
    });
    mermaidSources.forEach(({ el, code }, idx) => {
      el.removeAttribute("data-processed");
      el.textContent = code;
      window.mermaid
        .render(`flint-mmd-${idx}-${Date.now()}`, code)
        .then(({ svg }) => {
          el.innerHTML = svg;
          registerScrollFades();
        })
        .catch(() => {});
    });
  }

  let mathRendered = false;
  function tryRenderMath() {
    if (mathRendered || !window.katex || !window.renderMathInElement) return;
    mathRendered = true;
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
      ],
      throwOnError: false,
    });
    registerScrollFades();
    setTimeout(registerScrollFades, 200);
  }

  window.__flintTryMath = tryRenderMath;
  window.__flintTryMermaid = () => renderMermaidForTheme(root.getAttribute("data-theme") || "light");

  // Run immediately without waiting on external CDNs
  registerScrollFades();
  updateVerticalFade(tocScroll);
  tryRenderMath();
  renderMermaidForTheme(root.getAttribute("data-theme") || "light");
  window.addEventListener("load", () => {
    tryRenderMath();
    renderMermaidForTheme(root.getAttribute("data-theme") || "light");
    registerScrollFades();
    updateVerticalFade(tocScroll);
  });
})();
