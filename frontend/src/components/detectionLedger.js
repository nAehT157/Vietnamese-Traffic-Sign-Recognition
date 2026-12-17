/**
 * Recognized Vietnamese Traffic Signs Ledger Component (Static Image Results).
 * Restored original result-card design with the ROI ↔ QCVN comparison plates.
 */

export function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

export function requiresReview(det) {
  return Boolean(det.board || det.needs_review || det.verified === false);
}

export function isConfirmedDetection(det) {
  return Boolean(det && det.verified === true && !requiresReview(det));
}

export function isUnconfirmedValueReason(reason) {
  return ["value_missing", "value_conflict", "value_evidence_insufficient"].includes(String(reason || ""));
}

export function isValueFamilyCode(code) {
  return /^(?:P\.127|P\.115|P\.116|P\.117|P\.118|P\.119|R\.306)(?:-|$)/.test(String(code || ""));
}

export function isUndeterminedValue(det) {
  if (!det) return false;
  return det.value_display_state === "undetermined" || isUnconfirmedValueReason(det.review_reason);
}

const GENERIC_VALUE_NAMES = {
  "P.127": "Giới hạn tốc độ · Chưa xác định trị số",
  "R.306": "Tốc độ tối thiểu · Chưa xác định trị số",
  "P.115": "Giới hạn tải trọng · Chưa xác định trị số",
  "P.116": "Giới hạn tải trọng · Chưa xác định trị số",
  "P.117": "Giới hạn chiều cao · Chưa xác định trị số",
  "P.118": "Giới hạn chiều rộng · Chưa xác định trị số",
  "P.119": "Giới hạn chiều dài · Chưa xác định trị số",
};

export function valueFamilyBase(code) {
  const text = String(code || "");
  return text.includes("-") ? text.split("-")[0] : text;
}

export function displayCode(det) {
  if (!det) return "";
  if (isUndeterminedValue(det) && isValueFamilyCode(det.code)) {
    return det.display_code || valueFamilyBase(det.code);
  }
  return det.display_code || det.code || "";
}

export function displayName(det) {
  if (!det) return "Biển báo";
  if (isUndeterminedValue(det) && isValueFamilyCode(det.code)) {
    const base = det.display_code || valueFamilyBase(det.code);
    if (GENERIC_VALUE_NAMES[base]) return GENERIC_VALUE_NAMES[base];
  }
  return det.display_name_vi || det.name_vi || "Biển báo";
}

export function displayAction(det) {
  if (!det) return "";
  if (isUndeterminedValue(det)) {
    return "Trị số chưa được xác định chắc chắn; cần kiểm tra thủ công trước khi sử dụng.";
  }
  return det.action_vi || "";
}

export function valueSourceLabel(source) {
  const labels = {
    classifier_value: "Bộ phân loại (mô hình)",
    ocr: "OCR",
    "ocr+digit": "OCR + mẫu chữ số",
    digit_template: "Mẫu chữ số",
    code: "Suy ra từ mã (không độc lập)",
  };
  return labels[String(source || "")] || String(source || "Nguồn");
}

export function valueEvidenceRows(det) {
  const votes = Array.isArray(det?.value_evidence?.votes) ? det.value_evidence.votes : [];
  return votes.map((vote) => ({
    source: valueSourceLabel(vote.source),
    value: String(vote.value ?? ""),
    confidence: formatPercent(vote.confidence),
    usable: Boolean(vote.usable),
    accepted: Boolean(vote.accepted),
    reason: String(vote.reason || ""),
  }));
}

export function referenceTemplateUrl(det) {
  if (!det) return "";
  if (det.has_template === false) return "";
  if (isUnconfirmedValueReason(det.review_reason)) return "";
  if (det.value_confirmed === false) return "";
  const code = String(det.code || "");
  if (isValueFamilyCode(code)) {
    // A generic family template (P.127, P.115, ...) renders one concrete
    // number, so it must never stand in for an unread/unconfirmed value.
    if (!code.includes("-")) return "";
    if (!isConfirmedDetection(det)) return "";
  }
  return det.template_data_url || "";
}

export function reviewMessage(det) {
  if (!det) return "Cần kiểm tra lại ký hiệu trong ảnh.";
  if (det.board) return "Biểu tượng trên bảng minh họa. Kiểm tra mã trước khi sử dụng.";
  const reasons = {
    classifier_disagrees: "Các bước nhận dạng cho kết quả khác nhau.",
    classifier_weak_support: "Bộ phân loại chưa xác nhận chắc chắn ký hiệu này; cần kiểm tra thêm.",
    source_disagreement: "YOLO và bước xác minh hình dạng cho kết quả khác nhau.",
    raw_and_segmentation_disagree: "Ảnh gốc và ảnh tách nền cho kết quả khác nhau.",
    colour_rule_without_classifier_support: "Mã dựa trên màu sắc, chưa được bộ phân loại xác nhận.",
    unconfirmed_mapping: "Nhãn dữ liệu chưa có mẫu QCVN tương ứng.",
    low_confidence: "Chưa đủ bằng chứng để xác nhận mã biển.",
    low_yolo_conf_review: "Đề xuất YOLO có độ tin cậy thấp nhưng đã được bộ phân loại/hình dạng xác nhận; cần kiểm tra thủ công trước khi xác minh.",
    circle_aspect_review: "Biển báo dạng tròn có khung tỉ lệ bất thường (có thể nhầm với bảng/biển khác); cần kiểm tra thủ công.",
    empty_warning_core: "Tam giác cảnh báo trống ruột; cần kiểm tra lại ký hiệu.",
    colour_gate_review: "Cổng màu yếu nhưng có bằng chứng độc lập; cần kiểm tra lại.",
    concordant_review_gate: "YOLO và bộ phân loại đồng thuận nhưng cổng màu yếu; chỉ giữ để cần kiểm tra, chưa xác minh.",
    face_check: "Mã được xác định bằng hình dạng/ký hiệu, cần kiểm tra lại.",
    small_sign_rescue: "Biển nhỏ được cứu theo màu/classifier nhưng chưa xác nhận; cần kiểm tra thủ công.",
    sign_board: "Biểu tượng trên bảng minh họa, không phải biển thực địa.",
    board_illustration: "Biểu tượng trên bảng minh họa, không phải biển thực địa.",
    value_missing: "Biển cần trị số nhưng chưa đủ số/đơn vị để xác nhận; cần kiểm tra thủ công.",
    value_conflict: "Các nguồn đọc trị số mâu thuẫn; chưa xác minh giá trị.",
    value_evidence_insufficient: "Bằng chứng cho trị số chưa đủ; cần kiểm tra thủ công.",
    symbol_conflict: "YOLO và bộ phân loại bất đồng ký hiệu; cần kiểm tra hình mặt biển.",
    symbol_conflict_p130_p131a: "Chưa phân biệt được một vạch chéo (P.131a) với hai vạch X (P.130); cần kiểm tra.",
  };
  return reasons[det.review_reason] || det.review_reason || "Cần kiểm tra lại ký hiệu trong ảnh.";
}

/**
 * Human-readable origin of the displayed confidence score. Keeps detector,
 * classifier, verifier/template and QCVN fallback separate so users do not
 * mistake a fallback/template score for a YOLO detector score.
 */
export function confidenceSourceLabel(det) {
  if (!det) return "Pipeline";
  const engine = String(det.source_engine || "");
  if (/fallback/i.test(engine)) return "Fallback QCVN";
  const source = String(det.code_source || "");
  if (source === "yolo") return "Detector YOLO";
  if (source === "cls257" || source === "classifier") return "Bộ phân loại";
  if (source === "matcher") return "Mẫu QCVN";
  if (["verifier", "stop_verifier", "icon_verifier", "warning_verifier", "prohibitory_verifier"].includes(source)) {
    return "Bộ xác minh";
  }
  if (source === "face_check") return "Hình dạng/ký hiệu";
  if (source === "small_sign_rescue") return "Cứu biển nhỏ (cần duyệt)";
  if (source === "concordant_review_gate") return "Đồng thuận YOLO + bộ phân loại (cần duyệt)";
  if (source === "guide_rule") return "Quy tắc màu";
  if (source === "postprocess") return "Hậu xử lý";
  return engine || codeSourceLabel(source);
}

export function confidenceSourceTag(det) {
  if (!det) return "Pipeline";
  if (/fallback/i.test(String(det.source_engine || ""))) return "Fallback";
  const source = String(det.code_source || "");
  if (source === "yolo") return "YOLO";
  if (source === "cls257" || source === "classifier") return "Classifier";
  if (source === "matcher") return "Mẫu";
  if (["verifier", "stop_verifier", "icon_verifier", "warning_verifier", "prohibitory_verifier"].includes(source)) {
    return "Verifier";
  }
  if (source === "face_check") return "Face";
  if (source === "small_sign_rescue") return "Rescue";
  if (source === "concordant_review_gate") return "Đồng thuận";
  if (source === "guide_rule") return "Màu";
  if (source === "postprocess") return "Hậu xử lý";
  return codeSourceLabel(source);
}

export function codeSourceLabel(source) {
  const labels = {
    yolo: "YOLO",
    classifier: "Bộ phân loại",
    cls257: "QCVN257",
    matcher: "Mẫu QCVN",
    verifier: "Bộ xác minh",
    stop_verifier: "Xác minh STOP",
    guide_rule: "Quy tắc màu",
    face_check: "Kiểm tra hình dạng/ký hiệu",
    small_sign_rescue: "Cứu biển nhỏ (cần duyệt)",
    concordant_review_gate: "Đồng thuận YOLO + bộ phân loại (cần duyệt)",
    postprocess: "Hậu xử lý",
  };
  return labels[source] || source || "Pipeline";
}

export function formatPercent(value) {
  if (value === null || value === undefined || value === "") return "—";
  const n = Number(value);
  return Number.isFinite(n) ? `${Math.round(n * 100)}%` : "—";
}

export function detectionSummary(detections) {
  const rows = Array.isArray(detections) ? detections : [];
  const pending = rows.filter(requiresReview).length;
  const verified = rows.filter((det) => det.verified && !requiresReview(det)).length;
  return { total: rows.length, pending, verified, needsReview: pending };
}

export function renderDetections(detections, container, inference) {
  if (!container) return;

  if (!detections?.length) {
    if (inference?.status === "error") {
      container.textContent = "Lỗi nhận diện. Kiểm tra thiết bị và mô hình trước khi thử lại.";
      return;
    }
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
    const review = requiresReview(det);
    const pct = formatPercent(det.confidence);
    const yoloCoords = Array.isArray(det.bbox_yolo)
      ? det.bbox_yolo.map((v) => Number(v).toFixed(3)).join(" ")
      : "—";
    const bboxPx = Array.isArray(det.bbox_px) ? `[${det.bbox_px.join(", ")}]` : "—";
    // Never show a reference template when the backend explicitly marks the
    // mapping as having no template / unconfirmed mapping or the numeric value
    // is unconfirmed (template could display a concrete unconfirmed number).
    const referenceUrl = referenceTemplateUrl(det);
    const modelClassId = det.model_class_id ?? det.class_id ?? "—";
    const categoryLabel = det.category === "warning" ? "Biển cảnh báo" : det.category_vi || "Biển báo";
    const codeSource = codeSourceLabel(det.code_source);
    const scoreSource = confidenceSourceLabel(det);
    const reviewReason = review ? reviewMessage(det) : "";
    const shownCode = displayCode(det);
    const shownName = displayName(det);
    const undeterminedValue = isUndeterminedValue(det);
    const candidateCode = det.candidate_code || det.code || "—";
    const candidateValue = det.candidate_value_text || det.value_text || "—";
    const evidenceRows = valueEvidenceRows(det);
    const evidenceHtml = undeterminedValue
      ? `<div class="det-value-evidence">
          <p>Bằng chứng trị số (chưa xác định)</p>
          <dl class="det-specs">
            <dt>Mã ứng viên</dt><dd>${escapeHtml(candidateCode)}</dd>
            <dt>Trị số ứng viên</dt><dd>${escapeHtml(candidateValue)}</dd>
            <dt>Nguồn ứng viên</dt><dd>${escapeHtml(det.value_source || "—")} · ${escapeHtml(formatPercent(det.value_confidence))}</dd>
            ${evidenceRows.map((row) => `<dt>${escapeHtml(row.source)}</dt><dd>${escapeHtml(row.value)} · ${escapeHtml(row.confidence)} · ${row.accepted ? "chấp nhận" : "không chấp nhận"}${row.reason ? ` (${escapeHtml(row.reason)})` : ""}</dd>`).join("")}
          </dl>
        </div>`
      : "";
    const top3Html = (det.top3 || []).filter(cand => cand.code !== det.code)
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
    if (review) row.classList.add("needs-review");
    if (container.id) row.setAttribute("name", `${container.id}-selection`);
    row.dataset.resultKey = `${det.code}:${index}`;
    row.dataset.detIndex = String(index);
    row.open = openResultKey ? row.dataset.resultKey === openResultKey : index === 0;
    row.innerHTML = `
      <summary class="det-summary">
        <img class="det-thumbnail" width="42" height="42" alt="">
        <span class="det-identity">
          <span class="det-name">${escapeHtml(shownName)}</span>
          <span class="det-meta">
            <span class="signal-tag">${escapeHtml(shownCode)}</span>
            ${review ? '<strong class="det-review">Cần kiểm tra</strong>' : ""}
            <span>${escapeHtml(categoryLabel)}</span>
            <span class="det-source-tag">${escapeHtml(scoreSource)}</span>
          </span>
        </span>
        <span class="det-confidence" title="Nguồn điểm: ${escapeHtml(scoreSource)}"><span class="sr-only">Điểm nhận dạng: </span>${pct}<small class="det-confidence-source">${escapeHtml(confidenceSourceTag(det))}</small></span>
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
            <figcaption>${review ? "Mẫu dự kiến" : "Mẫu đối chiếu"}</figcaption>
          </figure>
        </div>

        <p class="det-meaning">${escapeHtml(review ? reviewMessage(det) : det.action_vi)}</p>
        <details class="det-details">
          <summary>Thông số nhận dạng</summary>
          <dl class="det-specs">
            <dt>Trạng thái</dt><dd>${review ? (undeterminedValue ? "Cần kiểm tra · Chưa xác định trị số" : "Cần kiểm tra") : "Đã xác minh"}</dd>
            ${review ? `<dt>Lý do</dt><dd>${escapeHtml(reviewReason)}</dd>` : ""}
            <dt>Nguồn</dt><dd>${escapeHtml(det.source_engine || "Pipeline")}</dd>
            <dt>Nguồn điểm</dt><dd>${escapeHtml(scoreSource)}</dd>
            <dt>Nguồn mã</dt><dd>${escapeHtml(codeSource)}</dd>
            ${det.board ? "<dt>Bảng minh họa</dt><dd>Có — không phải biển thực địa</dd>" : ""}
            <dt>Hình học</dt><dd>${escapeHtml(det.detected_geometry || "—")}</dd>
            <dt>Bbox pixel</dt><dd class="tabular">${escapeHtml(bboxPx)}</dd>
            <dt>Tọa độ YOLO</dt><dd class="tabular">[${escapeHtml(det.class_id)} ${yoloCoords}]</dd>
            <dt>Model class ID</dt><dd class="tabular">${escapeHtml(modelClassId)}</dd>
          </dl>
          ${evidenceHtml}
          ${top3Html ? `<p>Ứng viên khác từ bộ phân loại (thang điểm riêng, không phải xác suất của mã cuối)</p><div class="top3-bars">${top3Html}</div>` : ""}
        </details>
      </div>
    `;
    const codeTag = row.querySelector(".signal-tag");
    if (det.category) codeTag.classList.add(det.category);
    row.querySelector(".det-thumbnail").src = (review && det.roi_data_url) || referenceUrl || det.roi_data_url || "";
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
