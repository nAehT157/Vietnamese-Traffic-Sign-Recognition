import test from "node:test";
import assert from "node:assert/strict";

import { canvasBoxFromDetection } from "../src/components/overlayGeometry.js";

test("maps 960x540 API boxes onto the 1280x720 display canvas", () => {
  const meta = { drawX: 0, drawY: 0, drawWidth: 1280, drawHeight: 720, coordWidth: 960, coordHeight: 540 };
  const box = canvasBoxFromDetection([100, 50, 200, 150], meta);
  const expected = { x1: 400 / 3, y1: 200 / 3, x2: 800 / 3, y2: 200 };
  for (const key of Object.keys(expected)) {
    assert.ok(Math.abs(box[key] - expected[key]) < 1e-9, `${key}: ${box[key]} != ${expected[key]}`);
  }
});

test("uses API resolution instead of assuming display dimensions", () => {
  // A 480x270 API result must not be stretched as if it were 960x540.
  const meta = { drawX: 10, drawY: -20, drawWidth: 960, drawHeight: 540, coordWidth: 480, coordHeight: 270 };
  const box = canvasBoxFromDetection([40, 30, 80, 90], meta);
  assert.equal(box.x1, 90);
  assert.equal(box.y1, 40);
  assert.equal(box.x2, 170);
  assert.equal(box.y2, 160);
});

test("rejects missing or malformed boxes", () => {
  assert.equal(canvasBoxFromDetection(null, null), null);
  assert.equal(canvasBoxFromDetection([1, 2], { coordWidth: 0 }), null);
  assert.equal(canvasBoxFromDetection([1, 2, 3, 4], { coordWidth: 960, coordHeight: 540 }), null);
});
