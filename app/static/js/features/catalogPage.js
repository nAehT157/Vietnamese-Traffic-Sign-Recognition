/**
 * Thực nghiệm & QCVN · searchable QCVN 41:2019 catalog.
 * Each catalog sign can be run immediately through the real /process API.
 */

import { escapeHtml } from "../components/detectionLedger.js";
import { showToast } from "../components/toast.js";
import { getState, setParams, subscribe } from "../core/appState.js";
import { navigate } from "../core/router.js";
import { selectFile } from "../core/runner.js";

const CATEGORY_LABELS = {
  prohibitory: "Biển báo cấm",
  warning: "Biển nguy hiểm",
  mandatory: "Biển hiệu lệnh",
  informatory: "Biển chỉ dẫn",
};

function normalize(value) {
  return String(value ?? "")
    .toLowerCase()
    .normalize("NFD")
    .replace(/\p{Diacritic}/gu, "")
    .replace(/đ/g, "d")
    .replace(/\s+/g, " ")
    .trim();
}

function escapeAttribute(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => {
    const map = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    };
    return map[character];
  });
}

function composeCatalogFile(sign) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => {
      try {
        const size = 512;
        const signSize = 280;
        const canvas = document.createElement("canvas");
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext("2d");
        if (!ctx) throw new Error("Canvas 2D không khả dụng.");

        ctx.fillStyle = "#ebeef0";
        ctx.fillRect(0, 0, size, size);
        const naturalWidth = image.naturalWidth || signSize;
        const naturalHeight = image.naturalHeight || signSize;
        const scale = Math.min(signSize / naturalWidth, signSize / naturalHeight);
        const drawWidth = Math.round(naturalWidth * scale);
        const drawHeight = Math.round(naturalHeight * scale);
        ctx.drawImage(
          image,
          (size - drawWidth) / 2,
          (size - drawHeight) / 2,
          drawWidth,
          drawHeight
        );

        canvas.toBlob(
          (blob) => {
            if (!blob) {
              reject(new Error("Không tạo được ảnh mẫu QCVN."));
              return;
            }
            const safeCode = String(sign.code || "mau").replace(/[^\w.-]+/g, "-");
            resolve(new File([blob], `qcvn-${safeCode}.jpg`, { type: "image/jpeg" }));
          },
          "image/jpeg",
          0.94
        );
      } catch (err) {
        reject(err);
      }
    };
    image.onerror = () => reject(new Error("Không đọc được ảnh mẫu QCVN."));
    image.src = sign.thumb_url;
  });
}

export function initCatalogPage() {
  const $ = (id) => document.getElementById(id);

  const grid = $("catalogGrid");
  const filterRow = $("catalogFilters");
  const searchInput = $("catalogSearch");
  const resultCount = $("catalogResultCount");
  const countBadge = $("catalogCountBadge");
  const emptyState = $("catalogEmpty");
  const resetBtn = $("catalogResetBtn");
  const dialog = $("qcvnDialog");
  const lookupBtn = $("qcvnLookupBtn");
  const closeBtn = $("catalogCloseBtn");

  let bootstrap = null;
  let activeCategory = "all";
  let queryTokens = [];
  let catalogCards = [];

  async function quickTest(sign, button) {
    if (!sign) return;
    const originalLabel = button.textContent;
    button.disabled = true;
    button.textContent = "Đang chuẩn bị…";
    try {
      const file = await composeCatalogFile(sign);
      setParams({ detector_mode: "opencv" });
      showToast(`Đang chạy mẫu ${sign.code} với OpenCV Baseline.`, {
        type: "info",
        timeout: 2600,
      });
      navigate("detect");
      selectFile(file, {
        origin: "catalog",
        label: `${sign.code} · ${sign.name_vi}`,
      });
    } catch (err) {
      showToast(`Không chạy thử được mẫu ${sign.code}: ${err.message}`, { type: "error" });
    } finally {
      button.disabled = false;
      button.textContent = originalLabel;
    }
  }

  function render(boot) {
    const items = boot?.catalog_items || [];
    const categories = boot?.sign_categories || [];

    if (countBadge) countBadge.textContent = `${items.length} mẫu`;

    const counts = {};
    items.forEach((item) => {
      counts[item.category] = (counts[item.category] || 0) + 1;
    });

    if (filterRow) {
      filterRow.innerHTML = [
        `<button type="button" class="filter-chip" data-category="all" aria-pressed="true">Tất cả <span class="filter-count">${items.length}</span></button>`,
        ...categories.map((category) => {
          const label = CATEGORY_LABELS[category.id] || category.name_vi;
          return `<button type="button" class="filter-chip" data-category="${escapeAttribute(category.id)}" aria-pressed="false">${escapeHtml(label)} <span class="filter-count">${counts[category.id] || 0}</span></button>`;
        }),
      ].join("");
    }

    if (grid) {
      grid.innerHTML = items
        .map((sign) => {
          const searchText = normalize(
            [sign.code, sign.name_vi, sign.name_en, sign.category_vi, sign.action_vi, sign.visual_cue].join(" ")
          );
          return `
            <article class="catalog-card" data-category="${escapeAttribute(sign.category)}" data-search="${escapeAttribute(searchText)}">
              <div class="catalog-thumb">
                <img src="${sign.thumb_url}" alt="Mẫu biển báo ${escapeAttribute(sign.code)} ${escapeAttribute(sign.name_vi)}" loading="lazy" width="128" height="128">
                <span class="catalog-code">${escapeHtml(sign.code)}</span>
              </div>
              <div class="catalog-body">
                <span class="catalog-category">${escapeHtml(sign.category_vi)}</span>
                <h3 class="catalog-name">${escapeHtml(sign.name_vi)}</h3>
                <p class="catalog-meaning">${escapeHtml(sign.action_vi)}</p>
                <button type="button" class="btn btn-secondary btn-sm catalog-test-btn" data-catalog-code="${escapeAttribute(sign.code)}">
                  Chạy thử nhanh
                  <span aria-hidden="true">→</span>
                </button>
              </div>
            </article>
          `;
        })
        .join("");

      catalogCards = [...grid.querySelectorAll(".catalog-card")];
      catalogCards.forEach((card) => {
        const button = card.querySelector(".catalog-test-btn");
        const sign = items.find((item) => item.code === button?.dataset.catalogCode);
        button?.addEventListener("click", () => quickTest(sign, button));
      });
    }

    setActiveCategory("all");
    queryTokens = [];
    if (searchInput) searchInput.value = "";
    applyFilters();
  }

  function setActiveCategory(category) {
    activeCategory = category;
    filterRow?.querySelectorAll(".filter-chip").forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.category === category));
    });
  }

  function applyFilters() {
    let visible = 0;
    catalogCards.forEach((card) => {
      const matchesCategory =
        activeCategory === "all" || card.dataset.category === activeCategory;
      const haystack = card.dataset.search || "";
      const matchesQuery = queryTokens.every((token) => haystack.includes(token));
      const show = matchesCategory && matchesQuery;
      card.hidden = !show;
      if (show) visible += 1;
    });

    if (resultCount) {
      resultCount.textContent = `Hiển thị ${visible} / ${catalogCards.length} mẫu`;
    }
    if (emptyState) emptyState.hidden = visible !== 0;
    if (grid) grid.hidden = visible === 0;
  }

  filterRow?.addEventListener("click", (event) => {
    const button = event.target.closest(".filter-chip");
    if (!button) return;
    setActiveCategory(button.dataset.category || "all");
    applyFilters();
  });

  searchInput?.addEventListener("input", () => {
    queryTokens = normalize(searchInput.value).split(" ").filter(Boolean);
    applyFilters();
  });

  searchInput?.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && searchInput.value) {
      event.preventDefault();
      searchInput.value = "";
      queryTokens = [];
      applyFilters();
    }
  });

  resetBtn?.addEventListener("click", () => {
    if (searchInput) searchInput.value = "";
    queryTokens = [];
    setActiveCategory("all");
    applyFilters();
    searchInput?.focus();
  });

  lookupBtn?.addEventListener("click", () => {
    if (!dialog || dialog.open) return;
    dialog.showModal();
  });

  closeBtn?.addEventListener("click", () => dialog?.close?.());

  dialog?.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });

  const current = getState().bootstrap;
  if (current) {
    bootstrap = current;
    render(current);
  }

  subscribe((state) => {
    if (state.bootstrap && state.bootstrap !== bootstrap) {
      bootstrap = state.bootstrap;
      render(bootstrap);
    }
  });

  return {
    onEnter() {
      if (!bootstrap && getState().bootstrap) {
        bootstrap = getState().bootstrap;
        render(bootstrap);
      }
    },
  };
}
