export function displayCode(det) { return det.code; }
export function displayName(det) { return det.name_vi; }

export function escapeHtml(value) {
  const el = document.createElement("span");
  el.textContent = value;
  return el.innerHTML;
}

export function detectionSummary(detections) {
  return { total: detections.length };
}

export function renderDetections(detections, container) {
  container.replaceChildren();
  if (!detections.length) {
    container.innerHTML = '<div class="empty-ledger">Không phát hiện biển báo ở ngưỡng hiện tại.</div>';
    return;
  }
  detections.forEach((det, index) => {
    const row = document.createElement("details");
    row.className = "detection-row";
    row.dataset.detIndex = index;
    row.innerHTML = `
      <summary class="det-summary">
        <img class="det-thumbnail" width="42" height="42" alt="">
        <span class="det-identity">
          <span class="det-name">${escapeHtml(displayName(det))}</span>
          <span class="det-meta"><span class="signal-tag">${escapeHtml(displayCode(det))}</span></span>
        </span>
        <span class="det-confidence">${(det.confidence * 100).toFixed(1)}%</span>
        <span aria-hidden="true" class="det-chevron">⌄</span>
      </summary>
      <div class="det-content">
        <img class="det-crop" width="84" height="84" alt="Biển báo trong ảnh">
        <dl class="det-specs">
          <dt>ID lớp</dt><dd>${det.class_id}</dd>
          <dt>Hộp (px)</dt><dd>${det.bbox_px.map(Math.round).join(", ")}</dd>
        </dl>
      </div>`;
    row.querySelectorAll("img").forEach(img => { img.src = det.crop_url; });
    container.append(row);
  });
}
