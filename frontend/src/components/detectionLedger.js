/**
 * Recognized Vietnamese Traffic Signs Ledger Component.
 */

export function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

export function renderDetections(detections, container, clearFirst = true) {
  if (!container) return;

  if (!detections?.length) {
    if (clearFirst) {
      container.innerHTML = `
        <div class="empty-ledger">
          <p><strong>Chưa phát hiện biển báo</strong></p>
          <span class="empty-ledger-hint">Thử ảnh rõ hơn hoặc kiểm tra ngưỡng tin cậy nếu đang dùng YOLO.</span>
        </div>
      `;
    }
    return;
  }

  const openResultKey = clearFirst ? container.querySelector(".detection-row[open]")?.dataset.resultKey : undefined;
  const rows = detections.map((det, index) => {
    const pct = Math.round(det.confidence * 100);
    const yoloCoords = det.bbox_yolo.map((v) => v.toFixed(3)).join(" ");
    const isModelClass = det.code.startsWith("CLS-");
    const referenceUrl = isModelClass ? "" : det.template_data_url;
    const categoryLabel = det.category === "warning" ? "Biển cảnh báo" : det.category_vi;
    const top3Html = (det.top3 || [])
      .map((cand) => {
        const cp = Math.round(cand.score * 100);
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
    row.open = row.dataset.resultKey === openResultKey;
    row.innerHTML = `
      <summary class="det-summary">
        <img class="det-thumbnail" width="38" height="38" alt="">
        <span class="det-identity">
          <span class="det-name">${escapeHtml(det.name_vi)}</span>
          <span class="det-meta">
            <span class="signal-tag">${escapeHtml(det.code)}</span>
            <span>${escapeHtml(categoryLabel)}</span>
          </span>
        </span>
        <span class="det-confidence"><span class="sr-only">Độ tin cậy: </span>${pct}%</span>
        <svg class="det-chevron" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">
          <path d="m9 6 6 6-6 6"/>
        </svg>
      </summary>

      <div class="det-content">
        <div class="roi-comparison-plate">
          <figure class="roi-box">
            <img class="det-crop" width="84" height="84" alt="Vùng phát hiện cắt từ ảnh">
            <figcaption>Ảnh cắt</figcaption>
          </figure>
          <figure class="roi-box">
            ${referenceUrl
              ? '<img class="det-reference" width="84" height="84" alt="">'
              : '<span class="roi-missing">Chưa có mẫu</span>'}
            <figcaption>Mẫu QCVN</figcaption>
          </figure>
        </div>

        <p class="det-meaning">${escapeHtml(det.action_vi)}</p>
        <details class="det-details">
          <summary>Thông số nhận dạng</summary>
          <dl class="det-specs">
            <dt>Nguồn</dt><dd>${escapeHtml(det.source_engine || "Pipeline")}</dd>
            <dt>Hình học</dt><dd>${escapeHtml(det.detected_geometry)}</dd>
            <dt>Nhãn YOLO</dt><dd class="tabular">[${escapeHtml(det.class_id)} ${yoloCoords}]</dd>
          </dl>
          ${top3Html ? `<div class="top3-bars">${top3Html}</div>` : ""}
        </details>
      </div>
    `;
    const codeTag = row.querySelector(".signal-tag");
    if (!isModelClass && det.category) codeTag.classList.add(det.category);
    row.querySelector(".det-thumbnail").src = referenceUrl || det.roi_data_url;
    row.querySelector(".det-crop").src = det.roi_data_url;
    if (referenceUrl) {
      const referenceImage = row.querySelector(".det-reference");
      referenceImage.src = referenceUrl;
      referenceImage.alt = `Mẫu đối chiếu ${det.code}`;
    }
    return row;
  });

  if (clearFirst) {
    container.replaceChildren(...rows);
  } else {
    container.querySelector(".empty-ledger")?.remove();
    container.prepend(...rows.reverse());
  }
}
