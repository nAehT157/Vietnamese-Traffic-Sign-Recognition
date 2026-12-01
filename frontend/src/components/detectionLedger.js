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
  if (clearFirst) container.innerHTML = "";

  if (!detections || detections.length === 0) {
    if (clearFirst) {
      container.innerHTML = `
        <div class="empty-ledger">
          <p>Không phát hiện biển báo vượt ngưỡng tin cậy trong khung hình này.</p>
          <span style="font-size: 0.75rem;">Hãy thử giảm ngưỡng tin cậy YOLO hoặc kiểm tra lại thanh trượt nhiễu/mờ.</span>
        </div>
      `;
    }
    return;
  }

  const ordered = clearFirst ? [...detections].reverse() : detections;
  ordered.forEach((det) => {
    const pct = Math.round(det.confidence * 100);
    const yoloCoords = det.bbox_yolo.map((v) => v.toFixed(3)).join(" ");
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

    const row = document.createElement("div");
    row.className = "detection-row";
    row.innerHTML = `
      <div class="det-top">
        <div class="det-title-group">
          <h3>${escapeHtml(det.name_vi)}</h3>
          <span class="signal-tag ${escapeHtml(det.category)}">${escapeHtml(det.code)} · ${escapeHtml(det.category_vi)}</span>
        </div>
        <span class="conf-pill">${pct}%</span>
      </div>

      <div class="roi-comparison-plate">
        <div class="roi-box">
          <img src="${det.roi_data_url}" alt="Vùng ROI cắt từ ảnh">
          <span>Vùng ROI thực tế</span>
        </div>
        <div class="roi-box">
          <img src="${det.template_data_url}" alt="Mẫu chuẩn QCVN ${escapeHtml(det.code)}">
          <span>Đối chiếu chuẩn</span>
        </div>
      </div>

      <p class="det-meaning">${escapeHtml(det.action_vi)}</p>
      <div class="det-specs">
        YOLO [${det.class_id} ${yoloCoords}] · Nguồn: ${escapeHtml(det.source_engine || "Pipeline")} · Hình học: ${escapeHtml(det.detected_geometry)}
      </div>
      <div class="top3-bars">${top3Html}</div>
    `;
    container.prepend(row);
  });
}
