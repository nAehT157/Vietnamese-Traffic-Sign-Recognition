/**
 * Recognized Vietnamese Traffic Signs Ledger Component (Static Image Results).
 * Restored original result-card design with the ROI ↔ QCVN comparison plates.
 */

export function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

export function renderDetections(detections, container) {
  if (!container) return;

  if (!detections?.length) {
    container.innerHTML = `
      <div class="empty-ledger">
        <p><strong>Chưa phát hiện biển báo</strong></p>
        <span class="empty-ledger-hint">Thử hạ nhẹ ngưỡng tin cậy YOLO, tăng kích thước suy luận (800/960px) hoặc chuyển sang chế độ phù hợp với loại ảnh.</span>
      </div>
    `;
    return;
  }

  const openResultKey = container.querySelector(".detection-row[open]")?.dataset.resultKey;
  const rows = detections.map((det, index) => {
    const pct = Math.round((Number(det.confidence) || 0) * 100);
    const yoloCoords = Array.isArray(det.bbox_yolo)
      ? det.bbox_yolo.map((v) => Number(v).toFixed(3)).join(" ")
      : "—";
    const bboxPx = Array.isArray(det.bbox_px) ? `[${det.bbox_px.join(", ")}]` : "—";
    const referenceUrl = det.template_data_url || "";
    const categoryLabel = det.category === "warning" ? "Biển cảnh báo" : det.category_vi || "Biển báo";
    const top3Html = (det.top3 || [])
      .map((cand) => {
        const cp = Math.round((Number(cand.score) || 0) * 100);
        return `
          <div class="prob-row">
            <span>${escapeHtml(cand.code)}</span>
            <div class="prob-track"><div class="prob-fill" style="width:${cp}%"></div></div>
            <span>${cp}%</span>
          </div>
        `;
      })
      .join("");

    const row = document.createElement("details");
    row.className = "detection-row";
    if (container.id) row.setAttribute("name", `${container.id}-selection`);
    row.dataset.resultKey = `${det.code}:${index}`;
    row.dataset.detIndex = String(index);
    row.open = openResultKey ? row.dataset.resultKey === openResultKey : index === 0;
    row.innerHTML = `
      <summary class="det-summary">
        <img class="det-thumbnail" width="42" height="42" alt="">
        <span class="det-identity">
          <span class="det-name">${escapeHtml(det.name_vi)}</span>
          <span class="det-meta">
            <span class="signal-tag">${escapeHtml(det.code)}</span>
            <span>${escapeHtml(categoryLabel)}</span>
          </span>
        </span>
        <span class="det-confidence"><span class="sr-only">Độ tin cậy: </span>${pct}%</span>
        <svg class="det-chevron" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">
          <path d="m9 6 6 6-6 6"/>
        </svg>
      </summary>

      <div class="det-content">
        <div class="roi-comparison-plate">
          <figure class="roi-box">
            <img class="det-crop" width="84" height="84" alt="Vùng phát hiện cắt từ ảnh">
            <figcaption>Ảnh cắt (ROI)</figcaption>
          </figure>
          <figure class="roi-box">
            ${referenceUrl
              ? '<img class="det-reference" width="84" height="84" alt="">'
              : '<span class="roi-missing">Chưa có mẫu QCVN</span>'}
            <figcaption>Mẫu đối chiếu</figcaption>
          </figure>
        </div>

        <p class="det-meaning">${escapeHtml(det.action_vi)}</p>
        <details class="det-details">
          <summary>Thông số nhận dạng</summary>
          <dl class="det-specs">
            <dt>Nguồn</dt><dd>${escapeHtml(det.source_engine || "Pipeline")}</dd>
            <dt>Hình học</dt><dd>${escapeHtml(det.detected_geometry || "—")}</dd>
            <dt>Bbox pixel</dt><dd class="tabular">${escapeHtml(bboxPx)}</dd>
            <dt>Tọa độ YOLO</dt><dd class="tabular">[${escapeHtml(det.class_id)} ${yoloCoords}]</dd>
          </dl>
          ${top3Html ? `<div class="top3-bars">${top3Html}</div>` : ""}
        </details>
      </div>
    `;
    const codeTag = row.querySelector(".signal-tag");
    if (det.category) codeTag.classList.add(det.category);
    row.querySelector(".det-thumbnail").src = referenceUrl || det.roi_data_url || "";
    row.querySelector(".det-crop").src = det.roi_data_url || "";
    if (referenceUrl) {
      const referenceImage = row.querySelector(".det-reference");
      referenceImage.src = referenceUrl;
      referenceImage.alt = `Mẫu đối chiếu ${det.code}`;
    }
    return row;
  });

  container.replaceChildren(...rows);
}
