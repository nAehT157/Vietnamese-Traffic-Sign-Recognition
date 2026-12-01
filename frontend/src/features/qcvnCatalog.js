/**
 * Analytics, Dataset Metadata & Filterable QCVN 41:2019 Catalog Feature Module.
 */

import { escapeHtml } from "../components/detectionLedger.js";

export function renderAnalyticsAndCatalog(bootData) {
  const datasetTableBody = document.getElementById("datasetMetaBody");
  const protocolTableBody = document.getElementById("evalProtocolBody");
  const trainedMetricsPanel = document.getElementById("trainedMetricsPanel");
  const filterBar = document.getElementById("catalogFilterBar");
  const catalogGrid = document.getElementById("qcvnCatalogGrid");

  const ds = bootData.dataset_meta;
  if (datasetTableBody && ds) {
    const pc = ds.preprocessing_config;
    datasetTableBody.innerHTML = `
      <tr>
        <th>Tên bộ dữ liệu</th>
        <td>${escapeHtml(ds.name)} (<a href="${escapeHtml(ds.source_url)}" target="_blank" rel="noopener">${escapeHtml(ds.source)}</a>)</td>
      </tr>
      <tr>
        <th>Quy mô &amp; Định dạng</th>
        <td class="tabular">${Number(ds.total_images).toLocaleString("vi-VN")} ảnh · ${escapeHtml(ds.format)} · ${escapeHtml(ds.color_space)}</td>
      </tr>
      <tr>
        <th>Độ phân giải gốc</th>
        <td class="tabular">${escapeHtml((ds.resolutions || []).join("; "))}</td>
      </tr>
      <tr>
        <th>Chuẩn gán nhãn YOLO</th>
        <td class="tabular">${escapeHtml(ds.annotation_format)}</td>
      </tr>
      <tr>
        <th>Chuẩn hóa kích thước</th>
        <td>${escapeHtml(pc.img_size)}</td>
      </tr>
      <tr>
        <th>Khử nhiễu &amp; Tăng tương phản</th>
        <td>Bilateral (${escapeHtml(pc.bilateral)}) + CLAHE (${escapeHtml(pc.clahe)})</td>
      </tr>
      <tr>
        <th>Chia tập &amp; Augmentation</th>
        <td>Train / Val (<span class="tabular">VAL_RATIO = ${pc.val_ratio}</span>, <span class="tabular">SEED = ${pc.random_seed}</span>) / Test; nhân bản <span class="tabular">${pc.augment_copies}</span> bản tăng cường trên tập Train (${escapeHtml((pc.augmentations || []).join(", "))})</td>
      </tr>
    `;
  }

  if (protocolTableBody && ds && ds.evaluation_protocol) {
    protocolTableBody.innerHTML = ds.evaluation_protocol
      .map(
        (row) => `
        <tr>
          <td>
            <strong>${escapeHtml(String(row.stage).replace("—", ":"))}</strong><br>
            <span style="color: var(--ink-secondary); font-size: var(--text-xs);">${escapeHtml(row.method)}</span>
          </td>
          <td>${escapeHtml(row.metrics_scope)}</td>
        </tr>
      `
      )
      .join("");
  }

  if (trainedMetricsPanel && bootData.trained_metrics) {
    const tm = bootData.trained_metrics;
    trainedMetricsPanel.hidden = false;
    document.getElementById("tmPrecision").textContent = tm.precision;
    document.getElementById("tmRecall").textContent = tm.recall;
    document.getElementById("tmMap50").textContent = tm.map50;
    document.getElementById("tmMap95").textContent = tm.map50_95;
  }

  const items = bootData.catalog_items || [];
  const cats = bootData.sign_categories || [];

  if (filterBar) {
    filterBar.innerHTML = [
      `<button type="button" class="seg-btn cat-filter-btn" data-category="all" aria-pressed="true">Tất cả (${items.length})</button>`,
      ...cats.map(
        (c) =>
          `<button type="button" class="seg-btn cat-filter-btn" data-category="${escapeHtml(c.id)}" aria-pressed="false">${escapeHtml(c.name_vi)}</button>`
      ),
    ].join("");
  }

  if (catalogGrid) {
    catalogGrid.innerHTML = items
      .map(
        (sign) => `
        <article class="catalog-cell" data-sign-category="${escapeHtml(sign.category)}">
          <img src="${sign.thumb_url}" alt="Mẫu biển báo ${escapeHtml(sign.code)} ${escapeHtml(sign.name_vi)}">
          <div>
            <h3>${escapeHtml(sign.name_vi)}</h3>
            <span class="signal-tag ${escapeHtml(sign.category)}">${escapeHtml(sign.code)} · ${escapeHtml(sign.category_vi)}</span>
            <p>${escapeHtml(sign.action_vi)}</p>
          </div>
        </article>
      `
      )
      .join("");
  }

  document.querySelectorAll(".cat-filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cat = btn.dataset.category;
      document.querySelectorAll(".cat-filter-btn").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn))
      );
      document.querySelectorAll("#qcvnCatalogGrid .catalog-cell").forEach((card) => {
        card.hidden = cat !== "all" && card.dataset.signCategory !== cat;
      });
    });
  });
}
