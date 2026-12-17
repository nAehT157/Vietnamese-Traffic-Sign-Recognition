import test from "node:test";
import assert from "node:assert/strict";

import {
  codeSourceLabel,
  confidenceSourceLabel,
  confidenceSourceTag,
  detectionSummary,
  displayAction,
  displayCode,
  displayName,
  formatPercent,
  isConfirmedDetection,
  isUndeterminedValue,
  isValueFamilyCode,
  referenceTemplateUrl,
  requiresReview,
  reviewMessage,
  valueEvidenceRows,
} from "../src/components/detectionLedger.js";

test("requiresReview honours board, needs_review and verified flags", () => {
  assert.equal(requiresReview({ needs_review: true }), true);
  assert.equal(requiresReview({ verified: false }), true);
  assert.equal(requiresReview({ board: true }), true);
  assert.equal(requiresReview({ verified: true, needs_review: false, board: false }), false);
});

test("isConfirmedDetection gates voice/alerts away from review or board detections", () => {
  assert.equal(isConfirmedDetection({ verified: true, needs_review: false, board: false }), true);
  assert.equal(isConfirmedDetection({ verified: true, needs_review: true, board: false }), false);
  assert.equal(isConfirmedDetection({ verified: true, needs_review: false, board: true }), false);
  assert.equal(isConfirmedDetection({ verified: false, needs_review: false, board: false }), false);
  assert.equal(isConfirmedDetection({ verified: true }), true);
  assert.equal(isConfirmedDetection(null), false);
});

test("detectionSummary separates detected regions from verified regions", () => {
  const summary = detectionSummary([
    { code: "W.208", verified: false, needs_review: true, board: true },
    { code: "R.122", verified: true, needs_review: false, board: false },
    { code: "P.139", verified: false, needs_review: true, board: false },
  ]);
  assert.deepEqual(summary, { total: 3, pending: 2, verified: 1, needsReview: 2 });
});

test("formatPercent and code source labels are stable", () => {
  assert.equal(formatPercent(0.985), "99%");
  assert.equal(formatPercent(0.984), "98%");
  assert.equal(formatPercent(null), "—");
  assert.equal(codeSourceLabel("face_check"), "Kiểm tra hình dạng/ký hiệu");
  assert.equal(codeSourceLabel("yolo"), "YOLO");
  assert.equal(codeSourceLabel(""), "Pipeline");
});

test("confidence source distinguishes detector, classifier, verifier and fallback", () => {
  assert.equal(confidenceSourceLabel({ code_source: "yolo", source_engine: "YOLO" }), "Detector YOLO");
  assert.equal(confidenceSourceLabel({ code_source: "cls257", source_engine: "YOLO + postprocess" }), "Bộ phân loại");
  assert.equal(confidenceSourceLabel({ code_source: "verifier", source_engine: "YOLO + postprocess" }), "Bộ xác minh");
  assert.equal(confidenceSourceLabel({ code_source: "matcher", source_engine: "YOLO + postprocess" }), "Mẫu QCVN");
  assert.equal(confidenceSourceLabel({ code_source: "yolo", source_engine: "QCVN fallback" }), "Fallback QCVN");
  assert.equal(confidenceSourceTag({ code_source: "face_check", source_engine: "YOLO + postprocess" }), "Face");
  assert.equal(confidenceSourceTag({ code_source: "stop_verifier", source_engine: "YOLO + postprocess" }), "Verifier");
  assert.equal(confidenceSourceTag({ code_source: "yolo", source_engine: "QCVN fallback" }), "Fallback");
});

test("review messages cover board/colour-gate reasons and avoid confident guidance", () => {
  assert.match(reviewMessage({ board: true }), /bảng minh họa/);
  assert.match(reviewMessage({ review_reason: "colour_gate_review" }), /cần kiểm tra lại/);
  assert.match(reviewMessage({ review_reason: "classifier_disagrees" }), /khác nhau/);
  assert.match(reviewMessage({ review_reason: "small_sign_rescue" }), /chưa xác nhận/);
  assert.match(reviewMessage({ review_reason: "sign_board" }), /không phải biển thực địa/);
  assert.match(reviewMessage({}), /Cần kiểm tra/);
  const rescued = {
    verified: false, needs_review: true, board: false,
    review_reason: "small_sign_rescue", code_source: "small_sign_rescue",
  };
  assert.equal(requiresReview(rescued), true);
  assert.equal(isConfirmedDetection(rescued), false);
  assert.equal(confidenceSourceLabel(rescued), "Cứu biển nhỏ (cần duyệt)");
  assert.equal(confidenceSourceTag(rescued), "Rescue");
});

test("concordant review source/message stays distinct and review-only", () => {
  const d = {
    verified: false, needs_review: true, board: false,
    code_source: "concordant_review_gate", review_reason: "concordant_review_gate",
  };
  assert.match(reviewMessage(d), /chưa xác minh/);
  assert.equal(confidenceSourceLabel(d), "Đồng thuận YOLO + bộ phân loại (cần duyệt)");
  assert.equal(confidenceSourceTag(d), "Đồng thuận");
  assert.equal(codeSourceLabel("concordant_review_gate"), "Đồng thuận YOLO + bộ phân loại (cần duyệt)");
  assert.equal(requiresReview(d), true);
  assert.equal(isConfirmedDetection(d), false);
});

test("real API payload: template/voice only for an independent confirmed value", () => {
  const template = "data:image/png;base64,AAAA";
  // Shape of the backend payload after Fix 08 (value_confirmed added).
  const confirmed100 = {
    code: "P.127-100", verified: true, needs_review: false, board: false,
    review_reason: "", value_text: "100 km/h", value_source: "classifier_value",
    value_confirmed: true, has_template: true, template_data_url: template,
  };
  const conflict40 = {
    code: "P.127-40", verified: false, needs_review: true, board: false,
    review_reason: "value_conflict", value_text: "40 km/h", value_source: "digit_template",
    value_confirmed: false, has_template: false, template_data_url: "",
  };
  const missingGeneric = {
    code: "P.127", verified: false, needs_review: true, board: false,
    review_reason: "value_missing", value_text: "", value_source: "",
    value_confirmed: false, has_template: false, template_data_url: "",
  };
  const weak50 = {
    code: "P.127-50", verified: false, needs_review: true, board: false,
    review_reason: "classifier_weak_support", value_text: "50 km/h",
    value_source: "digit_template", has_template: true, template_data_url: template,
  };
  const genericWithTemplate = {
    code: "P.127", verified: true, needs_review: false, board: false,
    review_reason: "", value_text: "60 km/h", value_source: "ocr",
    value_confirmed: true, has_template: true, template_data_url: template,
  };
  const symbolReview = {
    code: "P.130", verified: false, needs_review: true, board: false,
    review_reason: "symbol_conflict_p130_p131a", has_template: true,
    template_data_url: template,
  };

  assert.equal(isValueFamilyCode("P.127"), true);
  assert.equal(isValueFamilyCode("P.127-100"), true);
  assert.equal(isValueFamilyCode("R.306-60"), true);
  assert.equal(isValueFamilyCode("P.130"), false);

  assert.equal(isConfirmedDetection(confirmed100), true);
  assert.equal(referenceTemplateUrl(confirmed100), template);

  for (const det of [conflict40, missingGeneric, weak50]) {
    assert.equal(isConfirmedDetection(det), false, det.code);
    assert.equal(referenceTemplateUrl(det), "", det.code);
    assert.equal(requiresReview(det), true, det.code);
  }
  // A generic family template shows one fixed number (P.127 -> 50), so even a
  // "verified" generic payload must not display it as the observed value.
  assert.equal(isConfirmedDetection(genericWithTemplate), true);
  assert.equal(referenceTemplateUrl(genericWithTemplate), "");
  // Non-numeric symbols may still show their QCVN icon while under review.
  assert.equal(referenceTemplateUrl(symbolReview), template);
});

test("value conflict displays generic family name/code and keeps candidates in evidence details", () => {
  const conflict = {
    code: "P.127-80",
    display_code: "P.127",
    display_name_vi: "Giới hạn tốc độ · Chưa xác định trị số",
    name_vi: "Tốc độ tối đa cho phép (80 km/h)",
    action_vi: "Cấm các xe cơ giới chạy vượt quá tốc độ tối đa 80 km/h trên đoạn đường này.",
    verified: false,
    needs_review: true,
    board: false,
    review_reason: "value_conflict",
    value_display_state: "undetermined",
    value_text: "80 km/h",
    value_source: "classifier_value",
    value_confidence: 0.99,
    candidate_code: "P.127-80",
    candidate_value_text: "80 km/h",
    value_confirmed: false,
    has_template: false,
    template_data_url: "",
    value_evidence: {
      conflict: true,
      votes: [
        { source: "classifier_value", value: "80", confidence: 0.99, usable: true, accepted: false, reason: "conflicts_with_independent_reader_audit" },
        { source: "digit_template", value: "60", confidence: 0.74, usable: true, accepted: false, reason: "speed_value_audit_conflict" },
      ],
    },
  };
  assert.equal(isUndeterminedValue(conflict), true);
  assert.equal(displayCode(conflict), "P.127");
  assert.equal(displayName(conflict), "Giới hạn tốc độ · Chưa xác định trị số");
  assert.doesNotMatch(displayName(conflict), /80|60/);
  assert.doesNotMatch(displayAction(conflict), /80|60/);
  assert.equal(displayCode(conflict).includes("-"), false);
  assert.equal(referenceTemplateUrl(conflict), "");
  assert.equal(requiresReview(conflict), true);
  assert.equal(isConfirmedDetection(conflict), false);
  const rows = valueEvidenceRows(conflict);
  assert.equal(rows.length, 2);
  assert.equal(rows[0].source, "Bộ phân loại (mô hình)");
  assert.equal(rows[1].source, "Mẫu chữ số");
  assert.equal(rows[1].value, "60");

  // Old backend payload without display fields still falls back to generic display.
  const legacyConflict = {
    code: "P.127-10",
    name_vi: "Tốc độ tối đa cho phép (10 km/h)",
    action_vi: "Cấm chạy quá 10 km/h.",
    verified: false,
    needs_review: true,
    review_reason: "value_conflict",
    value_text: "10 km/h",
  };
  assert.equal(displayCode(legacyConflict), "P.127");
  assert.equal(displayName(legacyConflict), "Giới hạn tốc độ · Chưa xác định trị số");
  assert.doesNotMatch(displayAction(legacyConflict), /10/);

  // Confirmed values keep their concrete family code/name.
  const confirmed = {
    code: "P.127-100",
    name_vi: "Tốc độ tối đa cho phép (100 km/h)",
    verified: true,
    needs_review: false,
    board: false,
    review_reason: "",
    value_confirmed: true,
    value_display_state: "confirmed",
    display_code: "P.127-100",
    display_name_vi: "Tốc độ tối đa cho phép (100 km/h)",
  };
  assert.equal(isUndeterminedValue(confirmed), false);
  assert.equal(displayCode(confirmed), "P.127-100");
  assert.equal(displayName(confirmed), "Tốc độ tối đa cho phép (100 km/h)");
  assert.equal(displayAction(confirmed), "");
});
