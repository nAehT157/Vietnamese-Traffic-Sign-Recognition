import test from "node:test";
import assert from "node:assert/strict";

import {
  codeSourceLabel,
  confidenceSourceLabel,
  confidenceSourceTag,
  detectionSummary,
  formatPercent,
  isConfirmedDetection,
  requiresReview,
  reviewMessage,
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
