/**
 * VN-TSR shared application state.
 * One in-memory store keeps the selected image, processing parameters and the
 * latest backend result available to all three hash-routed pages.
 */

export const DEFAULT_PARAMS = Object.freeze({
  experiment: "E0",
  slice_size: 640,
  slice_overlap: 0.2,
  merge_iou: 0.5,
  sahi_filter: "E1",
  diameter: 5,
  sigma_color: 40,
  sigma_space: 40,
  clip_limit: 2,
  grid: 8,
  gamma: 0.8,
  yolo_conf: 0.25,
  yolo_iou: 0.70,
});

const initialSource = Object.freeze({
  type: "upload",
  file: null,
  label: "Chưa chọn ảnh",
  previewUrl: "",
  objectUrl: "",
});

let state = {
  bootstrap: null,
  health: {
    online: null,
    yolo_loaded: false,
    yolo_model_path: null,
    yolo_num_classes: 0,
    error: "",
  },
  source: { ...initialSource },
  params: { ...DEFAULT_PARAMS },
  lastResult: null,
  lastLatencyMs: 0,
  lastResultAt: 0,
  selectedStage: 4,
  running: false,
  lastError: "",
};

const listeners = new Set();

export function getState() {
  return state;
}

export function subscribe(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function update(patch) {
  const next = typeof patch === "function" ? patch(state) : patch;
  state = { ...state, ...next };
  listeners.forEach((listener) => {
    try {
      listener(state);
    } catch (err) {
      // A failing page listener must not break the other pages.
      console.error("VN-TSR state listener error:", err);
    }
  });
  return state;
}

export function setBootstrap(bootstrap) {
  update({ bootstrap: bootstrap || null });
}

export function setHealth(health) {
  update((current) => ({
    health: {
      ...current.health,
      ...health,
    },
  }));
}

export function setSource(source) {
  update((current) => {
    const previousObjectUrl = current.source.objectUrl;
    const nextSource = { ...initialSource, ...source };
    if (previousObjectUrl && previousObjectUrl !== nextSource.objectUrl) {
      URL.revokeObjectURL(previousObjectUrl);
    }
    return { source: nextSource, lastResult: null, lastLatencyMs: 0, lastError: "", running: false };
  });
}

export function setParams(patch) {
  update((current) => ({
    params: { ...current.params, ...patch },
  }));
}

export function setResult(result) {
  const latency = Number(result?.timing?.total_ms);
  update({
    lastResult: result || null,
    lastLatencyMs: Number.isFinite(latency) ? latency : 0,
    lastResultAt: result ? Date.now() : 0,
    lastError: "",
  });
}

export function setSelectedStage(index) {
  const safeIndex = Math.max(0, Math.min(4, Number(index) || 0));
  update({ selectedStage: safeIndex });
}

export function setRunning(running) {
  update({ running: Boolean(running) });
}

export function setError(message) {
  update({ lastError: message || "" });
}

export function getSourceLabel() {
  return state.source.label || "ảnh hiện tại";
}

export function basename(path) {
  if (!path) return "";
  const parts = String(path).split(/[\\/]/);
  return parts[parts.length - 1] || "";
}

export function paramsChanged(applied, current) {
  return Object.keys(DEFAULT_PARAMS).some(key => applied[key] !== current[key]);
}

export function modelInputUrl(result, source) {
  return result.stages.S2 || result.stages.S1 || source.previewUrl;
}
