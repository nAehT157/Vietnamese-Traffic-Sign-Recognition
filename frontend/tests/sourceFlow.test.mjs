import test from "node:test";
import assert from "node:assert/strict";

globalThis.window = { location: { port: "5050" } };

const { getState } = await import("../src/core/appState.js");
const { selectFile, selectScene, runCurrent } = await import("../src/core/runner.js");

test("file, clipboard and camera uploads select the YOLO upload path", async () => {
  for (const [origin, name, type] of [
    ["file", "photo.jpg", "image/jpeg"],
    ["paste", "clipboard-image.png", "image/png"],
    ["camera", "camera-frame.jpg", "image/jpeg"],
  ]) {
    const file = new File([new Uint8Array([1, 2, 3])], name, { type });
    selectFile(file, { origin, run: false });
    const state = getState();
    assert.equal(state.source.type, "upload");
    assert.equal(state.source.origin, origin);
    assert.equal(state.source.label, name);
    assert.equal(state.params.detector_mode, "yolo");
    assert.equal(state.params.yolo_conf, 0.35);
    assert.ok(state.source.objectUrl);
  }
  selectScene({ id: "urban_no_entry_speed", title: "Cảnh mẫu" }, { run: false });
  assert.equal(getState().source.type, "scene");
  assert.equal(getState().params.detector_mode, "hybrid");
});

test("upload runs multipart POST /api/v1/process with frontend params", async () => {
  let captured = null;
  globalThis.fetch = async (url, init) => {
    captured = { url: String(url), init };
    return {
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => ({
        detections: [],
        stages: [],
        resolution: { width: 32, height: 32 },
        inference: { status: "no_sign" },
      }),
    };
  };
  const file = new File([new Uint8Array([1, 2, 3, 4])], "clipboard-image.png", { type: "image/png" });
  selectFile(file, { origin: "paste", run: false });
  const result = await runCurrent({ reason: "test" });
  assert.ok(result);
  assert.equal(captured.url, "/api/v1/process");
  assert.equal(captured.init.method, "POST");
  assert.ok(captured.init.body instanceof FormData);
  const params = JSON.parse(captured.init.body.get("params"));
  assert.equal(params.detector_mode, "yolo");
  assert.equal(params.yolo_conf, 0.35);
  assert.equal(params.fast_stream, undefined);
  assert.ok(captured.init.body.get("image"));
  assert.equal(getState().lastError, "");
});
