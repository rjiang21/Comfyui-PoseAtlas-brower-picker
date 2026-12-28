// ComfyUI-PoseAtlas-Browser Frontend Extension
// Full-gallery visual asset browser & multi-select loader for HRuiCcc/RuiC-PoseAtlas.

(async function initPoseAtlasBrowser() {
  async function resolveApp() {
    if (window.comfyAPI?.app?.app) return window.comfyAPI.app.app;
    if (window.app) return window.app;
    try {
      const mod = await import("../../scripts/app.js");
      return mod.app;
    } catch {
      return null;
    }
  }

  const app = await resolveApp();
  if (!app) {
    console.error("[PoseAtlas-Browser] Could not resolve ComfyUI app instance.");
    return;
  }

  const API_CATALOG = "/poseatlas_browser/catalog";
  const API_REFRESH = "/poseatlas_browser/refresh";
  const API_IMAGE = "/poseatlas_browser/image";

  const ATLAS_META = {
    costume: { label: "衣装", icon: "👗", aspect: "2 / 3" },
    pose: { label: "姿势", icon: "🧍", aspect: "3 / 4" },
    portrait: { label: "人像", icon: "🧑", aspect: "4 / 5" },
  };

  let catalogPromise = null;
  let catalogCache = null;
  let itemLookup = new Map();

  function imgUrl(atlas, id, quality = "thumb") {
    return `${API_IMAGE}?atlas=${encodeURIComponent(atlas)}&id=${encodeURIComponent(id)}&quality=${encodeURIComponent(quality)}`;
  }

  function indexCatalog(cat) {
    const map = new Map();
    for (const c of cat.costumes || []) map.set(`costume:${c.id}`, c);
    for (const p of cat.poses || []) {
      map.set(`pose:${p.id}`, p);
      if (!map.has(`pose:${p.group_id}`)) map.set(`pose:${p.group_id}`, p);
    }
    for (const f of cat.portraits || []) map.set(`portrait:${f.id}`, f);
    itemLookup = map;
  }

  async function loadCatalog(force = false) {
    if (catalogCache && !force) return catalogCache;
    if (catalogPromise && !force) return catalogPromise;

    catalogPromise = (async () => {
      if (force) {
        await fetch(API_REFRESH, { method: "POST" });
      }
      const res = await fetch(API_CATALOG);
      const data = await res.json();
      if (!res.ok || !data.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      catalogCache = data.catalog;
      indexCatalog(catalogCache);
      return catalogCache;
    })();

    try {
      return await catalogPromise;
    } catch (err) {
      catalogPromise = null;
      throw err;
    }
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function injectStyles() {
    if (document.getElementById("pab-styles")) return;
    const style = document.createElement("style");
    style.id = "pab-styles";
    style.textContent = `
      .pab-node-wrap {
        width: 100%;
        height: 100%;
        box-sizing: border-box;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
        color: #e6eaf2;
        display: flex;
        flex-direction: column;
        gap: 8px;
        padding: 6px;
        user-select: none;
      }
      .pab-node-bar {
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
      }
      .pab-btn {
        background: #2b3140;
        color: #e6eaf2;
        border: 1px solid #3f485e;
        border-radius: 6px;
        padding: 5px 10px;
        font-size: 12px;
        cursor: pointer;
        transition: background 0.15s, border-color 0.15s;
        line-height: 1.2;
      }
      .pab-btn:hover { background: #374054; border-color: #6b7ba4; }
      .pab-btn-primary {
        background: #4f6ef7;
        border-color: #6783ff;
        color: #fff;
        font-weight: 600;
      }
      .pab-btn-primary:hover { background: #5e7bff; }
      .pab-btn-sm { padding: 3px 7px; font-size: 11px; }
      .pab-btn-danger:hover { background: #6b2630; border-color: #b44353; }
      .pab-select {
        background: #1c202a;
        color: #e6eaf2;
        border: 1px solid #394256;
        border-radius: 6px;
        padding: 4px 8px;
        font-size: 12px;
        outline: none;
      }
      .pab-slots {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 8px;
        flex: 1;
        min-height: 0;
      }
      .pab-slots.pab-slots-single {
        grid-template-columns: 1fr;
      }
      .pab-slot {
        background: #181c24;
        border: 1px solid #2e3545;
        border-radius: 8px;
        display: flex;
        flex-direction: column;
        overflow: hidden;
        min-height: 0;
      }
      .pab-slot-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 5px 8px;
        background: #212633;
        font-size: 12px;
        font-weight: 600;
        border-bottom: 1px solid #2d3444;
      }
      .pab-slot-body {
        position: relative;
        flex: 1;
        min-height: 130px;
        display: flex;
        align-items: center;
        justify-content: center;
        cursor: pointer;
        background: #12151c;
        overflow: hidden;
      }
      .pab-slot-body:hover { outline: 2px solid #4f6ef7; outline-offset: -2px; }
      .pab-slot-body img {
        width: 100%;
        height: 100%;
        object-fit: contain;
        display: block;
      }
      .pab-slot-empty {
        text-align: center;
        color: #7d879d;
        font-size: 12px;
        padding: 12px;
        line-height: 1.5;
      }
      .pab-slot-foot {
        padding: 5px 7px;
        font-size: 11px;
        color: #a9b3c9;
        border-top: 1px solid #282e3d;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        background: #1c202a;
      }

      /* Fullscreen Modal Overlay */
      .pab-overlay {
        position: fixed;
        inset: 0;
        z-index: 100000;
        background: rgba(8, 10, 15, 0.82);
        backdrop-filter: blur(6px);
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 20px;
        box-sizing: border-box;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
        color: #e6eaf2;
      }
      .pab-modal {
        width: min(1420px, 96vw);
        height: min(920px, 92vh);
        background: #131720;
        border: 1px solid #2c3447;
        border-radius: 14px;
        display: flex;
        flex-direction: column;
        overflow: hidden;
        box-shadow: 0 24px 64px rgba(0, 0, 0, 0.65);
      }
      .pab-m-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 12px 16px;
        background: #1a1f2c;
        border-bottom: 1px solid #2a3245;
      }
      .pab-tabs {
        display: flex;
        align-items: center;
        gap: 6px;
      }
      .pab-tab {
        background: #232939;
        color: #aeb8ce;
        border: 1px solid #323b50;
        border-radius: 8px;
        padding: 7px 14px;
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
      }
      .pab-tab:hover { color: #fff; border-color: #5a6a91; }
      .pab-tab.active {
        background: #4f6ef7;
        border-color: #6c88ff;
        color: #fff;
      }
      .pab-m-filters {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        padding: 10px 16px;
        background: #161b26;
        border-bottom: 1px solid #262e40;
      }
      .pab-search {
        flex: 1;
        min-width: 220px;
        background: #0f131b;
        color: #eef2fa;
        border: 1px solid #323b50;
        border-radius: 7px;
        padding: 7px 11px;
        font-size: 13px;
        outline: none;
      }
      .pab-search:focus { border-color: #5e7bff; }
      .pab-count {
        font-size: 12px;
        color: #8f9bb4;
        margin-left: auto;
      }
      .pab-m-body {
        flex: 1;
        overflow-y: auto;
        padding: 14px 16px;
      }
      .pab-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
        gap: 12px;
      }
      .pab-card {
        background: #1a1f2c;
        border: 2px solid #283042;
        border-radius: 10px;
        overflow: hidden;
        cursor: pointer;
        display: flex;
        flex-direction: column;
        transition: transform 0.12s, border-color 0.12s, box-shadow 0.12s;
        position: relative;
      }
      .pab-card:hover {
        transform: translateY(-2px);
        border-color: #5a74f0;
      }
      .pab-card.selected {
        border-color: #36d399;
        box-shadow: 0 0 0 2px rgba(54, 211, 153, 0.35);
      }
      .pab-card-img-box {
        position: relative;
        width: 100%;
        background: #10131a;
        overflow: hidden;
      }
      .pab-card-img-box img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
      }
      .pab-badge-sel {
        position: absolute;
        top: 6px;
        left: 6px;
        background: #10b981;
        color: #062118;
        font-weight: 700;
        font-size: 11px;
        padding: 2px 7px;
        border-radius: 999px;
      }
      .pab-zoom-btn {
        position: absolute;
        top: 6px;
        right: 6px;
        background: rgba(15, 19, 27, 0.78);
        color: #e6eaf2;
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 6px;
        padding: 3px 6px;
        font-size: 11px;
        cursor: pointer;
      }
      .pab-zoom-btn:hover { background: #4f6ef7; border-color: #6c88ff; }
      .pab-card-meta {
        padding: 7px 8px;
        display: flex;
        flex-direction: column;
        gap: 4px;
      }
      .pab-card-title {
        font-size: 12px;
        font-weight: 600;
        color: #e6eaf2;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }
      .pab-card-sub {
        font-size: 11px;
        color: #8f9bb4;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }
      .pab-angles {
        display: flex;
        gap: 3px;
        flex-wrap: wrap;
        margin-top: 2px;
      }
      .pab-angle-pill {
        background: #252c3d;
        color: #b7c2d9;
        border: 1px solid #353f57;
        border-radius: 4px;
        padding: 1px 5px;
        font-size: 10px;
        cursor: pointer;
      }
      .pab-angle-pill.active {
        background: #4f6ef7;
        border-color: #6e8aff;
        color: #fff;
      }
      .pab-more-wrap {
        text-align: center;
        padding: 18px 0 6px;
      }
      .pab-m-foot {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 10px 16px;
        background: #1a1f2c;
        border-top: 1px solid #2a3245;
      }
      .pab-tray {
        display: flex;
        align-items: center;
        gap: 10px;
        flex: 1;
        overflow-x: auto;
      }
      .pab-tray-item {
        display: flex;
        align-items: center;
        gap: 8px;
        background: #121620;
        border: 1px solid #2d364a;
        border-radius: 8px;
        padding: 5px 8px;
        min-width: 175px;
        max-width: 240px;
      }
      .pab-tray-item.filled { border-color: #36d399; }
      .pab-tray-thumb {
        width: 36px;
        height: 44px;
        border-radius: 5px;
        background: #1d2332;
        object-fit: cover;
        flex-shrink: 0;
      }
      .pab-tray-info {
        flex: 1;
        min-width: 0;
        font-size: 11px;
      }
      .pab-tray-label { color: #8f9bb4; font-weight: 600; }
      .pab-tray-val {
        color: #eef2fa;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }

      /* Lightbox Detail Overlay */
      .pab-lightbox {
        position: fixed;
        inset: 0;
        z-index: 100001;
        background: rgba(5, 7, 12, 0.88);
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 24px;
      }
      .pab-lb-box {
        width: min(960px, 92vw);
        height: min(760px, 88vh);
        background: #151a25;
        border: 1px solid #343f57;
        border-radius: 12px;
        display: grid;
        grid-template-columns: 1.2fr 0.8fr;
        overflow: hidden;
      }
      .pab-lb-img-wrap {
        background: #0c0f16;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 14px;
        overflow: hidden;
      }
      .pab-lb-img-wrap img {
        max-width: 100%;
        max-height: 100%;
        object-fit: contain;
      }
      .pab-lb-side {
        padding: 16px;
        display: flex;
        flex-direction: column;
        gap: 12px;
        overflow-y: auto;
        border-left: 1px solid #293246;
      }
      .pab-tag-cloud {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
      }
      .pab-tag-chip {
        background: #232a3c;
        border: 1px solid #36415c;
        border-radius: 999px;
        padding: 3px 9px;
        font-size: 11px;
        color: #d6deef;
      }
    `;
    document.head.appendChild(style);
  }

  // Open the Fullscreen Gallery Modal
  async function openBrowserModal({ mode, initialTab, selection, onApply }) {
    injectStyles();

    const state = {
      tab: initialTab || "costume",
      search: "",
      poseView: "group", // "group" | "flat"
      filters: {
        costume: { cat: "", group: "", color: "" },
        pose: { series: "", category: "", angle: "" },
        portrait: { sec: "", hair: "" },
      },
      draft: {
        portrait: selection.portrait || "",
        costume: selection.costume || "",
        pose: selection.pose || "",
      },
      singleDraft: {
        atlas: selection.atlas || initialTab || "costume",
        id: selection.id || "",
      },
      renderCount: 72,
      poseGroupActiveAngle: {}, // groupId -> variantId
    };

    const overlay = document.createElement("div");
    overlay.className = "pab-overlay";
    overlay.innerHTML = `
      <div class="pab-modal">
        <div class="pab-m-head">
          <div style="display:flex;align-items:center;gap:12px;">
            <strong style="font-size:15px;">PoseAtlas 全图鉴素材浏览器</strong>
            <div class="pab-tabs"></div>
          </div>
          <div style="display:flex;align-items:center;gap:8px;">
            <button class="pab-btn" data-act="refresh" title="重新从远程拉取最新图鉴索引">↻ 刷新索引</button>
            <button class="pab-btn" data-act="close">✕ 关闭 (Esc)</button>
          </div>
        </div>
        <div class="pab-m-filters"></div>
        <div class="pab-m-body">
          <div style="padding:48px;text-align:center;color:#9aa6c0;">正在加载 RuiC-PoseAtlas 全部 4,345 条素材索引...</div>
        </div>
        <div class="pab-m-foot">
          <div class="pab-tray"></div>
          <div style="display:flex;gap:8px;flex-shrink:0;">
            <button class="pab-btn" data-act="close">取消</button>
            <button class="pab-btn pab-btn-primary" data-act="apply">✓ 确认应用到节点</button>
          </div>
        </div>
      </div>
    `;
    document.body.appendChild(overlay);

    const tabsEl = overlay.querySelector(".pab-tabs");
    const filtersEl = overlay.querySelector(".pab-m-filters");
    const bodyEl = overlay.querySelector(".pab-m-body");
    const trayEl = overlay.querySelector(".pab-tray");

    let catalog = null;
    let lightboxEl = null;

    function closeLightbox() {
      if (lightboxEl) {
        lightboxEl.remove();
        lightboxEl = null;
      }
    }

    function closeModal() {
      closeLightbox();
      document.removeEventListener("keydown", onKeyDown);
      overlay.remove();
    }

    function onKeyDown(e) {
      if (e.key === "Escape") {
        if (lightboxEl) closeLightbox();
        else closeModal();
      }
    }
    document.addEventListener("keydown", onKeyDown);

    function isSelected(atlas, id) {
      if (mode === "combo") return state.draft[atlas] === id;
      return state.singleDraft.atlas === atlas && state.singleDraft.id === id;
    }

    function selectAsset(atlas, id, { forceSelect = false } = {}) {
      if (mode === "combo") {
        if (forceSelect) {
          state.draft[atlas] = id;
        } else {
          state.draft[atlas] = state.draft[atlas] === id ? "" : id;
        }
      } else {
        state.singleDraft.atlas = atlas;
        state.singleDraft.id = id;
      }
      renderTray();
      updateCardSelectionBadges();
    }

    function updateCardSelectionBadges() {
      bodyEl.querySelectorAll(".pab-card").forEach((card) => {
        const a = card.dataset.atlas;
        const id = card.dataset.id;
        const sel = isSelected(a, id);
        card.classList.toggle("selected", sel);
        const existing = card.querySelector(".pab-badge-sel");
        if (sel && !existing) {
          const b = document.createElement("div");
          b.className = "pab-badge-sel";
          b.textContent = "✓ 已选";
          card.querySelector(".pab-card-img-box").appendChild(b);
        } else if (!sel && existing) {
          existing.remove();
        }
      });
    }

    function renderTabs() {
      if (!catalog) return;
      const t = catalog.totals;
      const defs = [
        { key: "costume", text: `👗 衣装 (${t.costume})` },
        { key: "pose", text: `🧍 姿势 (${t.pose_groups}组 / ${t.pose})` },
        { key: "portrait", text: `🧑 人像 (${t.portrait})` },
      ];
      tabsEl.innerHTML = defs
        .map(
          (d) =>
            `<button class="pab-tab ${state.tab === d.key ? "active" : ""}" data-tab="${d.key}">${d.text}</button>`
        )
        .join("");
      tabsEl.querySelectorAll(".pab-tab").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.tab = btn.dataset.tab;
          state.search = "";
          state.renderCount = 72;
          renderTabs();
          renderFilters();
          renderGrid();
        });
      });
    }

    function buildSelectHtml(id, placeholder, options, value) {
      const opts = [`<option value="">${placeholder}</option>`].concat(
        options.map(
          (o) =>
            `<option value="${escapeHtml(o.key)}" ${o.key === value ? "selected" : ""}>${escapeHtml(o.label)}${o.count ? ` (${o.count})` : ""}</option>`
        )
      );
      return `<select class="pab-select" data-filter="${id}">${opts.join("")}</select>`;
    }

    function renderFilters() {
      if (!catalog) return;
      const f = catalog.filters;
      let extra = "";

      if (state.tab === "costume") {
        const cur = state.filters.costume;
        extra =
          buildSelectHtml("cat", "全部季节", f.costume.categories, cur.cat) +
          buildSelectHtml("group", "全部品类", f.costume.groups, cur.group) +
          buildSelectHtml("color", "全部色系", f.costume.colors, cur.color);
      } else if (state.tab === "pose") {
        const cur = state.filters.pose;
        extra =
          buildSelectHtml("series", "全部系列", f.pose.series, cur.series) +
          buildSelectHtml("category", "全部分类", f.pose.categories, cur.category) +
          buildSelectHtml("angle", "全部视角", f.pose.angles, cur.angle) +
          `<select class="pab-select" data-pose-view="1">
            <option value="group" ${state.poseView === "group" ? "selected" : ""}>按姿势组 (288)</option>
            <option value="flat" ${state.poseView === "flat" ? "selected" : ""}>展开全部视角 (1439)</option>
          </select>`;
      } else if (state.tab === "portrait") {
        const cur = state.filters.portrait;
        extra =
          buildSelectHtml("sec", "全部分区", f.portrait.sections, cur.sec) +
          buildSelectHtml("hair", "全部发型", f.portrait.hairs, cur.hair);
      }

      filtersEl.innerHTML = `
        <input class="pab-search" type="search" value="${escapeHtml(state.search)}" placeholder="搜索编号、中/英/日标签或名称（如 蕾丝 / dress / P019 / 短发）...">
        ${extra}
        <button class="pab-btn" data-act="random-tab">🎲 随机选一张</button>
        <button class="pab-btn" data-act="reset-filters">重置</button>
        <span class="pab-count" id="pab-match-count"></span>
      `;

      let timer = null;
      const searchInput = filtersEl.querySelector(".pab-search");
      searchInput.addEventListener("input", () => {
        clearTimeout(timer);
        timer = setTimeout(() => {
          state.search = searchInput.value.trim().toLowerCase();
          state.renderCount = 72;
          renderGrid();
        }, 120);
      });

      filtersEl.querySelectorAll("select[data-filter]").forEach((sel) => {
        sel.addEventListener("change", () => {
          state.filters[state.tab][sel.dataset.filter] = sel.value;
          state.renderCount = 72;
          renderGrid();
        });
      });

      const pvSel = filtersEl.querySelector("select[data-pose-view]");
      if (pvSel) {
        pvSel.addEventListener("change", () => {
          state.poseView = pvSel.value;
          state.renderCount = 72;
          renderGrid();
        });
      }

      filtersEl.querySelector('[data-act="reset-filters"]').addEventListener("click", () => {
        state.search = "";
        for (const k of Object.keys(state.filters[state.tab])) state.filters[state.tab][k] = "";
        state.renderCount = 72;
        renderFilters();
        renderGrid();
      });

      filtersEl.querySelector('[data-act="random-tab"]').addEventListener("click", () => {
        const items = getFilteredItems();
        if (!items.length) return;
        const pick = items[Math.floor(Math.random() * items.length)];
        if (state.tab === "pose" && state.poseView === "group") {
          const chosen = pick.variants[0];
          if (chosen) selectAsset("pose", chosen.id);
        } else {
          selectAsset(state.tab, pick.id);
        }
      });
    }

    function getFilteredItems() {
      if (!catalog) return [];
      const q = state.search;
      if (state.tab === "costume") {
        const { cat, group, color } = state.filters.costume;
        return catalog.costumes.filter(
          (x) =>
            (!cat || x.cat === cat) &&
            (!group || x.group === group) &&
            (!color || x.color === color) &&
            (!q || x.search.includes(q))
        );
      }
      if (state.tab === "pose") {
        const { series, category, angle } = state.filters.pose;
        if (state.poseView === "group") {
          return catalog.pose_groups.filter(
            (g) =>
              (!series || g.series === series) &&
              (!category || g.category === category) &&
              (!angle || g.variants.some((v) => v.angle === angle)) &&
              (!q || g.search.includes(q))
          );
        }
        return catalog.poses.filter(
          (x) =>
            (!series || x.series === series) &&
            (!category || x.category === category) &&
            (!angle || x.angle === angle) &&
            (!q || x.search.includes(q))
        );
      }
      const { sec, hair } = state.filters.portrait;
      return catalog.portraits.filter(
        (x) =>
          (!sec || x.sec === sec) &&
          (!hair || x.hair === hair) &&
          (!q || x.search.includes(q))
      );
    }

    function openLightbox(atlas, id, poseGroup = null) {
      closeLightbox();
      const item = itemLookup.get(`${atlas}:${id}`);
      if (!item) return;

      lightboxEl = document.createElement("div");
      lightboxEl.className = "pab-lightbox";

      let detailsHtml = "";
      if (atlas === "costume") {
        const chips = (item.tags_zh || [])
          .map((t, i) => `<span class="pab-tag-chip">${escapeHtml(t)} · ${escapeHtml(item.tags[i] || "")}</span>`)
          .join("");
        detailsHtml = `
          <div><strong>编号：</strong>${escapeHtml(item.id)}</div>
          <div><strong>分类：</strong>${escapeHtml(item.cat_zh)} / ${escapeHtml(item.group_zh)} / ${escapeHtml(item.color_zh)}</div>
          <div class="pab-tag-cloud">${chips}</div>
        `;
      } else if (atlas === "pose") {
        const angleBtns = poseGroup
          ? `<div style="display:flex;gap:6px;flex-wrap:wrap;">
              ${poseGroup.variants
                .map(
                  (v) =>
                    `<button class="pab-btn pab-btn-sm ${v.id === id ? "pab-btn-primary" : ""}" data-lb-angle="${escapeHtml(v.id)}">${escapeHtml(v.angle_zh)}</button>`
                )
                .join("")}
            </div>`
          : "";
        detailsHtml = `
          <div><strong>编号：</strong>${escapeHtml(item.id)}</div>
          <div><strong>名称：</strong>${escapeHtml(item.zh)}</div>
          <div style="color:#9aa6c0;font-size:12px;">${escapeHtml(item.en)}</div>
          <div><strong>系列 / 分类：</strong>${escapeHtml(item.series_zh)} · ${escapeHtml(item.category)} · ${escapeHtml(item.angle_zh)}</div>
          ${angleBtns}
        `;
      } else {
        detailsHtml = `
          <div><strong>编号：</strong>${escapeHtml(item.id)}</div>
          <div><strong>分区 / 发型：</strong>${escapeHtml(item.sec_zh)} · ${escapeHtml(item.hair_zh)}</div>
          ${item.style ? `<div><strong>细节：</strong>${escapeHtml(item.style)}</div>` : ""}
          <div style="color:#9aa6c0;font-size:12px;">原始尺寸：${item.w} × ${item.h}</div>
        `;
      }

      lightboxEl.innerHTML = `
        <div class="pab-lb-box">
          <div class="pab-lb-img-wrap">
            <img src="${imgUrl(atlas, id, "full")}" alt="${escapeHtml(item.title)}">
          </div>
          <div class="pab-lb-side">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong style="font-size:15px;">${ATLAS_META[atlas].icon} 原图预览</strong>
              <button class="pab-btn pab-btn-sm" data-lb-close="1">✕ 关闭</button>
            </div>
            ${detailsHtml}
            <div style="margin-top:auto;display:flex;gap:8px;">
              <button class="pab-btn pab-btn-primary" style="flex:1;" data-lb-pick="1">
                ${isSelected(atlas, id) ? "✓ 已选中（再次点击取消）" : "✓ 选定此素材"}
              </button>
            </div>
          </div>
        </div>
      `;

      lightboxEl.addEventListener("click", (e) => {
        if (e.target === lightboxEl) closeLightbox();
      });
      lightboxEl.querySelector("[data-lb-close]").addEventListener("click", closeLightbox);
      lightboxEl.querySelector("[data-lb-pick]").addEventListener("click", () => {
        selectAsset(atlas, id);
        if (atlas === "pose" && poseGroup) {
          state.poseGroupActiveAngle[poseGroup.id] = id;
          renderGrid();
        }
        closeLightbox();
      });
      lightboxEl.querySelectorAll("[data-lb-angle]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const nextId = btn.dataset.lbAngle;
          if (poseGroup) state.poseGroupActiveAngle[poseGroup.id] = nextId;
          openLightbox("pose", nextId, poseGroup);
        });
      });

      document.body.appendChild(lightboxEl);
    }

    function renderGrid() {
      if (!catalog) return;
      const items = getFilteredItems();
      const countEl = filtersEl.querySelector("#pab-match-count");
      if (countEl) countEl.textContent = `共匹配 ${items.length} 项`;

      if (!items.length) {
        bodyEl.innerHTML = `<div style="padding:48px;text-align:center;color:#8f9bb4;">没有找到匹配的素材，请调整筛选或搜索词。</div>`;
        return;
      }

      const slice = items.slice(0, state.renderCount);
      const aspect = ATLAS_META[state.tab].aspect;

      const grid = document.createElement("div");
      grid.className = "pab-grid";

      for (const entry of slice) {
        if (state.tab === "pose" && state.poseView === "group") {
          const angleFilter = state.filters.pose.angle;
          let activeVar =
            entry.variants.find((v) => v.id === state.poseGroupActiveAngle[entry.id]) ||
            (angleFilter && entry.variants.find((v) => v.angle === angleFilter)) ||
            entry.variants.find((v) => isSelected("pose", v.id)) ||
            entry.variants[0];
          if (!activeVar) continue;

          const card = document.createElement("div");
          const sel = isSelected("pose", activeVar.id);
          card.className = `pab-card ${sel ? "selected" : ""}`;
          card.dataset.atlas = "pose";
          card.dataset.id = activeVar.id;

          card.innerHTML = `
            <div class="pab-card-img-box" style="aspect-ratio:${aspect};">
              <img loading="lazy" decoding="async" src="${imgUrl("pose", activeVar.id, "thumb")}" alt="${escapeHtml(entry.zh)}">
              ${sel ? `<div class="pab-badge-sel">✓ 已选</div>` : ""}
              <button class="pab-zoom-btn" title="查看原图与全部视角">🔍</button>
            </div>
            <div class="pab-card-meta">
              <div class="pab-card-title" title="${escapeHtml(entry.zh)}">${escapeHtml(entry.no)} · ${escapeHtml(entry.zh)}</div>
              <div class="pab-card-sub">${escapeHtml(entry.series_zh)} · ${escapeHtml(entry.category)}</div>
              <div class="pab-angles">
                ${entry.variants
                  .map(
                    (v) =>
                      `<button class="pab-angle-pill ${v.id === activeVar.id ? "active" : ""}" data-vid="${escapeHtml(v.id)}">${escapeHtml(v.angle_zh)}</button>`
                  )
                  .join("")}
              </div>
            </div>
          `;

          card.querySelector(".pab-zoom-btn").addEventListener("click", (e) => {
            e.stopPropagation();
            openLightbox("pose", card.dataset.id, entry);
          });

          card.querySelectorAll(".pab-angle-pill").forEach((pill) => {
            pill.addEventListener("click", (e) => {
              e.stopPropagation();
              const vid = pill.dataset.vid;
              state.poseGroupActiveAngle[entry.id] = vid;
              card.dataset.id = vid;
              card.querySelector("img").src = imgUrl("pose", vid, "thumb");
              card.querySelectorAll(".pab-angle-pill").forEach((p) => p.classList.toggle("active", p === pill));
              selectAsset("pose", vid, { forceSelect: true });
            });
          });

          card.addEventListener("click", () => {
            selectAsset("pose", card.dataset.id);
          });

          grid.appendChild(card);
        } else {
          const card = document.createElement("div");
          const sel = isSelected(state.tab, entry.id);
          card.className = `pab-card ${sel ? "selected" : ""}`;
          card.dataset.atlas = state.tab;
          card.dataset.id = entry.id;

          let subtitle = "";
          if (state.tab === "costume") {
            subtitle = `${entry.cat_zh} · ${entry.group_zh} · ${(entry.tags_zh || []).slice(0, 3).join("/")}`;
          } else if (state.tab === "pose") {
            subtitle = `${entry.series_zh} · ${entry.category} · ${entry.angle_zh}`;
          } else {
            subtitle = `${entry.sec_zh} · ${entry.hair_zh}${entry.style ? ` · ${entry.style}` : ""}`;
          }

          card.innerHTML = `
            <div class="pab-card-img-box" style="aspect-ratio:${aspect};">
              <img loading="lazy" decoding="async" src="${imgUrl(state.tab, entry.id, "thumb")}" alt="${escapeHtml(entry.title)}">
              ${sel ? `<div class="pab-badge-sel">✓ 已选</div>` : ""}
              <button class="pab-zoom-btn" title="查看原图与标签">🔍</button>
            </div>
            <div class="pab-card-meta">
              <div class="pab-card-title" title="${escapeHtml(entry.title)}">${escapeHtml(entry.id)}${entry.zh ? ` · ${escapeHtml(entry.zh)}` : ""}</div>
              <div class="pab-card-sub" title="${escapeHtml(subtitle)}">${escapeHtml(subtitle)}</div>
            </div>
          `;

          card.querySelector(".pab-zoom-btn").addEventListener("click", (e) => {
            e.stopPropagation();
            openLightbox(state.tab, entry.id);
          });
          card.addEventListener("click", () => {
            selectAsset(state.tab, entry.id);
          });

          grid.appendChild(card);
        }
      }

      bodyEl.innerHTML = "";
      bodyEl.appendChild(grid);

      if (items.length > state.renderCount) {
        const more = document.createElement("div");
        more.className = "pab-more-wrap";
        more.innerHTML = `<button class="pab-btn">加载更多（已显示 ${slice.length} / ${items.length}）</button>`;
        more.querySelector("button").addEventListener("click", () => {
          state.renderCount += 72;
          renderGrid();
        });
        bodyEl.appendChild(more);
      }
    }

    function renderTray() {
      if (mode === "combo") {
        const slots = ["portrait", "costume", "pose"];
        trayEl.innerHTML = slots
          .map((atlas) => {
            const id = state.draft[atlas];
            const item = id ? itemLookup.get(`${atlas}:${id}`) : null;
            return `
              <div class="pab-tray-item ${id ? "filled" : ""}" data-tray-jump="${atlas}" style="cursor:pointer;">
                ${id ? `<img class="pab-tray-thumb" src="${imgUrl(atlas, id, "thumb")}">` : `<div class="pab-tray-thumb" style="display:flex;align-items:center;justify-content:center;font-size:16px;">${ATLAS_META[atlas].icon}</div>`}
                <div class="pab-tray-info">
                  <div class="pab-tray-label">${ATLAS_META[atlas].label}</div>
                  <div class="pab-tray-val">${id ? escapeHtml(item ? item.title : id) : "未选择"}</div>
                </div>
                ${id ? `<button class="pab-btn pab-btn-sm pab-btn-danger" data-tray-clear="${atlas}" title="清除">✕</button>` : ""}
              </div>
            `;
          })
          .join("");

        trayEl.querySelectorAll("[data-tray-clear]").forEach((btn) => {
          btn.addEventListener("click", (e) => {
            e.stopPropagation();
            state.draft[btn.dataset.trayClear] = "";
            renderTray();
            updateCardSelectionBadges();
          });
        });
        trayEl.querySelectorAll("[data-tray-jump]").forEach((el) => {
          el.addEventListener("click", () => {
            state.tab = el.dataset.trayJump;
            state.renderCount = 72;
            renderTabs();
            renderFilters();
            renderGrid();
          });
        });
      } else {
        const { atlas, id } = state.singleDraft;
        const item = id ? itemLookup.get(`${atlas}:${id}`) : null;
        trayEl.innerHTML = `
          <div class="pab-tray-item ${id ? "filled" : ""}" style="max-width:420px;">
            ${id ? `<img class="pab-tray-thumb" src="${imgUrl(atlas, id, "thumb")}">` : `<div class="pab-tray-thumb" style="display:flex;align-items:center;justify-content:center;font-size:16px;">${ATLAS_META[atlas].icon}</div>`}
            <div class="pab-tray-info">
              <div class="pab-tray-label">当前选中 · ${ATLAS_META[atlas].label}</div>
              <div class="pab-tray-val">${id ? escapeHtml(item ? item.title : id) : "请在上方点击任意素材"}</div>
            </div>
            ${id ? `<button class="pab-btn pab-btn-sm pab-btn-danger" data-single-clear="1">✕</button>` : ""}
          </div>
        `;
        const clr = trayEl.querySelector("[data-single-clear]");
        if (clr) {
          clr.addEventListener("click", () => {
            state.singleDraft.id = "";
            renderTray();
            updateCardSelectionBadges();
          });
        }
      }
    }

    overlay.querySelectorAll('[data-act="close"]').forEach((b) => b.addEventListener("click", closeModal));
    overlay.addEventListener("click", (e) => {
      if (e.target === overlay) closeModal();
    });

    overlay.querySelector('[data-act="apply"]').addEventListener("click", () => {
      if (mode === "combo") {
        onApply({ ...state.draft });
      } else {
        onApply({ ...state.singleDraft });
      }
      closeModal();
    });

    overlay.querySelector('[data-act="refresh"]').addEventListener("click", async () => {
      bodyEl.innerHTML = `<div style="padding:48px;text-align:center;color:#9aa6c0;">正在刷新上游 RuiC-PoseAtlas 索引...</div>`;
      try {
        catalog = await loadCatalog(true);
        renderTabs();
        renderFilters();
        renderGrid();
        renderTray();
      } catch (err) {
        bodyEl.innerHTML = `<div style="padding:48px;text-align:center;color:#f87171;">索引刷新失败：${escapeHtml(err.message)}</div>`;
      }
    });

    try {
      catalog = await loadCatalog(false);
      renderTabs();
      renderFilters();
      renderGrid();
      renderTray();
    } catch (err) {
      bodyEl.innerHTML = `<div style="padding:48px;text-align:center;color:#f87171;">加载 RuiC-PoseAtlas 索引失败：${escapeHtml(err.message)}<br><br>请确认 ComfyUI 服务器可访问 GitHub / jsDelivr。</div>`;
    }
  }

  function findWidget(node, name) {
    return (node.widgets || []).find((w) => w.name === name);
  }

  function setWidgetVal(w, val, node = null) {
    if (!w) return;
    w.value = val;
    if (typeof w.callback === "function") {
      try {
        w.callback(val);
      } catch {}
    }
    node?.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas(true, true);
  }

  function attachComboUI(node) {
    injectStyles();
    const wQuality = findWidget(node, "quality");
    const wPortrait = findWidget(node, "portrait_id");
    const wCostume = findWidget(node, "costume_id");
    const wPose = findWidget(node, "pose_id");
    const wPoseMode = findWidget(node, "pose_mode");
    const wBgMode = findWidget(node, "background_mode");
    const wDecouple = findWidget(node, "decouple_mode");
    const wStyleMode = findWidget(node, "style_mode");

    const wrap = document.createElement("div");
    wrap.className = "pab-node-wrap";
    wrap.innerHTML = `
      <div class="pab-node-bar">
        <button class="pab-btn pab-btn-primary" data-open="costume">🔍 打开全图鉴浏览器</button>
        <button class="pab-btn" data-rand-all="1">🎲 全部随机</button>
        <button class="pab-btn pab-btn-danger" data-clear-all="1">清空</button>
        <select class="pab-select" data-quick-bg="1" title="背景模式：保留原场景 / 去除背景仅留人物">
          <option value="keep_scene">背景: 保留原场景</option>
          <option value="clean_studio">背景: 纯棚拍去原景</option>
        </select>
        <select class="pab-select" data-quick-pm="1" title="姿势参考模式：3D 深度图 / 线稿">
          <option value="depth">姿势: 3D深度图</option>
          <option value="lineart">姿势: 线稿</option>
        </select>
        <select class="pab-select" data-quick-dc="1" title="背景与人物解耦：自动(换姿时启用解耦融合) / 始终 / 关闭">
          <option value="auto">解耦: 自动(换姿)</option>
          <option value="always">解耦: 始终开启</option>
          <option value="off">解耦: 关闭(直出)</option>
        </select>
        <select class="pab-select" data-quick-st="1" title="画风模式：跟随原图(完全中性) / 强锁写实摄影 / 强锁2D动漫">
          <option value="match_source">画风: 跟随原图(中性)</option>
          <option value="photorealistic">画风: 写实摄影</option>
          <option value="anime_2d">画风: 2D动漫</option>
        </select>
      </div>
      <div class="pab-slots">
        ${["portrait", "costume", "pose"]
          .map(
            (atlas) => `
          <div class="pab-slot" data-slot="${atlas}">
            <div class="pab-slot-head">
              <span>${ATLAS_META[atlas].icon} ${ATLAS_META[atlas].label}</span>
              <span style="display:flex;gap:3px;">
                <button class="pab-btn pab-btn-sm" data-rand="${atlas}" title="随机抽取">🎲</button>
                <button class="pab-btn pab-btn-sm pab-btn-danger" data-clr="${atlas}" title="清除">✕</button>
              </span>
            </div>
            <div class="pab-slot-body" data-open="${atlas}"></div>
            <div class="pab-slot-foot" data-foot="${atlas}">未选择</div>
          </div>
        `
          )
          .join("")}
      </div>
    `;

    const widgetMap = { portrait: wPortrait, costume: wCostume, pose: wPose };
    const quickBgSel = wrap.querySelector('[data-quick-bg="1"]');
    const quickPmSel = wrap.querySelector('[data-quick-pm="1"]');
    const quickDcSel = wrap.querySelector('[data-quick-dc="1"]');
    const quickStSel = wrap.querySelector('[data-quick-st="1"]');

    if (quickBgSel) {
      quickBgSel.addEventListener("change", () => {
        setWidgetVal(wBgMode, quickBgSel.value, node);
      });
    }
    if (quickPmSel) {
      quickPmSel.addEventListener("change", () => {
        setWidgetVal(wPoseMode, quickPmSel.value, node);
      });
    }
    if (quickDcSel) {
      quickDcSel.addEventListener("change", () => {
        setWidgetVal(wDecouple, quickDcSel.value, node);
      });
    }
    if (quickStSel) {
      quickStSel.addEventListener("change", () => {
        setWidgetVal(wStyleMode, quickStSel.value, node);
      });
    }

    function renderNodeCards() {
      if (quickBgSel && wBgMode) quickBgSel.value = String(wBgMode.value || "keep_scene");
      if (quickPmSel && wPoseMode) quickPmSel.value = String(wPoseMode.value || "depth");
      if (quickDcSel && wDecouple) quickDcSel.value = String(wDecouple.value || "auto");
      if (quickStSel && wStyleMode) quickStSel.value = String(wStyleMode.value || "match_source");
      for (const atlas of ["portrait", "costume", "pose"]) {
        const id = String(widgetMap[atlas]?.value || "").trim();
        const body = wrap.querySelector(`.pab-slot-body[data-open="${atlas}"]`);
        const foot = wrap.querySelector(`[data-foot="${atlas}"]`);
        const item = id ? itemLookup.get(`${atlas}:${id}`) : null;
        if (id) {
          body.innerHTML = `<img src="${imgUrl(atlas, id, "thumb")}" alt="${escapeHtml(id)}">`;
          foot.textContent = item ? item.title : id;
          foot.title = foot.textContent;
        } else {
          body.innerHTML = `<div class="pab-slot-empty">未选择<br>点击打开图库挑选</div>`;
          foot.textContent = "未选择（输出占位图）";
          foot.title = "";
        }
      }
    }

    wrap.querySelectorAll("[data-open]").forEach((el) => {
      el.addEventListener("click", () => {
        openBrowserModal({
          mode: "combo",
          initialTab: el.dataset.open || "costume",
          selection: {
            portrait: String(wPortrait?.value || "").trim(),
            costume: String(wCostume?.value || "").trim(),
            pose: String(wPose?.value || "").trim(),
          },
          onApply: (res) => {
            setWidgetVal(wPortrait, res.portrait || "", node);
            setWidgetVal(wCostume, res.costume || "", node);
            setWidgetVal(wPose, res.pose || "", node);
            renderNodeCards();
          },
        });
      });
    });

    wrap.querySelectorAll("[data-clr]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        setWidgetVal(widgetMap[btn.dataset.clr], "");
        renderNodeCards();
      });
    });

    wrap.querySelectorAll("[data-rand]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const atlas = btn.dataset.rand;
        try {
          const cat = await loadCatalog(false);
          const list = atlas === "costume" ? cat.costumes : atlas === "pose" ? cat.poses : cat.portraits;
          if (!list.length) return;
          const pick = list[Math.floor(Math.random() * list.length)];
          setWidgetVal(widgetMap[atlas], pick.id);
          renderNodeCards();
        } catch (err) {
          console.error("[PoseAtlas-Browser]", err);
        }
      });
    });

    wrap.querySelector('[data-rand-all="1"]').addEventListener("click", async () => {
      try {
        const cat = await loadCatalog(false);
        for (const [atlas, list] of [
          ["portrait", cat.portraits],
          ["costume", cat.costumes],
          ["pose", cat.poses],
        ]) {
          if (list.length) {
            const pick = list[Math.floor(Math.random() * list.length)];
            setWidgetVal(widgetMap[atlas], pick.id);
          }
        }
        renderNodeCards();
      } catch (err) {
        console.error("[PoseAtlas-Browser]", err);
      }
    });

    wrap.querySelector('[data-clear-all="1"]').addEventListener("click", () => {
      setWidgetVal(wPortrait, "");
      setWidgetVal(wCostume, "");
      setWidgetVal(wPose, "");
      renderNodeCards();
    });

    node.addDOMWidget("poseatlas_combo_ui", "poseatlas_combo_ui", wrap, {
      serialize: false,
      hideOnZoom: false,
      getMinHeight: () => 260,
    });

    const MIN_W = 540;
    const MIN_H = 420;
    node.setSize([Math.max(MIN_W, node.size?.[0] || 0), Math.max(MIN_H, node.size?.[1] || 0)]);

    for (const w of [wPortrait, wCostume, wPose, wQuality, wPoseMode, wBgMode, wDecouple, wStyleMode]) {
      if (!w) continue;
      const orig = w.callback;
      w.callback = function (...args) {
        const r = orig?.apply(this, args);
        renderNodeCards();
        return r;
      };
    }

    const prevOnConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
      const r = prevOnConfigure?.apply(this, args);
      setTimeout(renderNodeCards, 50);
      return r;
    };

    renderNodeCards();
    loadCatalog(false).then(renderNodeCards).catch(() => {});
  }

  function attachSingleUI(node) {
    injectStyles();
    const wAtlas = findWidget(node, "atlas");
    const wId = findWidget(node, "asset_id");

    const wrap = document.createElement("div");
    wrap.className = "pab-node-wrap";
    wrap.innerHTML = `
      <div class="pab-node-bar">
        <button class="pab-btn pab-btn-primary" data-open="1">🔍 浏览全部图鉴</button>
        <button class="pab-btn" data-rand="1">🎲 随机</button>
        <button class="pab-btn pab-btn-danger" data-clr="1">清除</button>
      </div>
      <div class="pab-slots pab-slots-single">
        <div class="pab-slot">
          <div class="pab-slot-head" data-head="1">👗 衣装</div>
          <div class="pab-slot-body" data-open="1"></div>
          <div class="pab-slot-foot" data-foot="1">未选择</div>
        </div>
      </div>
    `;

    function renderSingle() {
      const atlas = String(wAtlas?.value || "costume");
      const id = String(wId?.value || "").trim();
      const head = wrap.querySelector('[data-head="1"]');
      const body = wrap.querySelector(".pab-slot-body");
      const foot = wrap.querySelector('[data-foot="1"]');
      const meta = ATLAS_META[atlas] || ATLAS_META.costume;
      head.textContent = `${meta.icon} ${meta.label}`;
      const item = id ? itemLookup.get(`${atlas}:${id}`) : null;
      if (id) {
        body.innerHTML = `<img src="${imgUrl(atlas, id, "thumb")}" alt="${escapeHtml(id)}">`;
        foot.textContent = item ? item.title : id;
        foot.title = foot.textContent;
      } else {
        body.innerHTML = `<div class="pab-slot-empty">点击浏览全部 4,345 条素材</div>`;
        foot.textContent = "未选择";
      }
    }

    wrap.querySelectorAll('[data-open="1"]').forEach((el) => {
      el.addEventListener("click", () => {
        const atlas = String(wAtlas?.value || "costume");
        openBrowserModal({
          mode: "single",
          initialTab: atlas,
          selection: { atlas, id: String(wId?.value || "").trim() },
          onApply: (res) => {
            if (res.atlas) setWidgetVal(wAtlas, res.atlas);
            setWidgetVal(wId, res.id || "");
            renderSingle();
          },
        });
      });
    });

    wrap.querySelector('[data-rand="1"]').addEventListener("click", async () => {
      const atlas = String(wAtlas?.value || "costume");
      try {
        const cat = await loadCatalog(false);
        const list = atlas === "costume" ? cat.costumes : atlas === "pose" ? cat.poses : cat.portraits;
        if (!list.length) return;
        const pick = list[Math.floor(Math.random() * list.length)];
        setWidgetVal(wId, pick.id);
        renderSingle();
      } catch (err) {
        console.error("[PoseAtlas-Browser]", err);
      }
    });

    wrap.querySelector('[data-clr="1"]').addEventListener("click", () => {
      setWidgetVal(wId, "");
      renderSingle();
    });

    node.addDOMWidget("poseatlas_single_ui", "poseatlas_single_ui", wrap, {
      serialize: false,
      hideOnZoom: false,
      getMinHeight: () => 240,
    });

    node.setSize([Math.max(300, node.size?.[0] || 0), Math.max(380, node.size?.[1] || 0)]);

    for (const w of [wAtlas, wId]) {
      if (!w) continue;
      const orig = w.callback;
      w.callback = function (...args) {
        const r = orig?.apply(this, args);
        renderSingle();
        return r;
      };
    }

    const prevOnConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
      const r = prevOnConfigure?.apply(this, args);
      setTimeout(renderSingle, 50);
      return r;
    };

    renderSingle();
    loadCatalog(false).then(renderSingle).catch(() => {});
  }

  app.registerExtension({
    name: "PoseAtlas.Browser",
    async beforeRegisterNodeDef(nodeType, nodeData) {
      if (nodeData.name === "PoseAtlasComboBrowser") {
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
          const r = onNodeCreated?.apply(this, arguments);
          attachComboUI(this);
          return r;
        };
      } else if (nodeData.name === "PoseAtlasSingleBrowser") {
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
          const r = onNodeCreated?.apply(this, arguments);
          attachSingleUI(this);
          return r;
        };
      }
    },
  });

  console.log("[PoseAtlas-Browser] Frontend extension registered.");
})();
