/**
 * VN-TSR shared application state.
 * One in-memory store keeps the selected image, processing parameters and the
 * latest backend result available to all three hash-routed pages.
 */

export const DEFAULT_PARAMS = Object.freeze({
  detector_mode: "yolo",
  detector_profile: "c2",
  yolo_conf: 0.35,
  yolo_iou: 0.45,
  yolo_imgsz: 640,
  agnostic_nms: true,

  enable_bilateral: true,
  bilateral_d: 5,
  sigma_color: 40,
  sigma_space: 40,

  enable_clahe: true,
  clahe_clip: 2.0,
  clahe_grid: 8,

  noise_sigma: 0,
  blur_kernel: 1,
  brightness_shift: 0,
  rotate_deg: 0,
});

export const DEFAULT_IMAGE_PARAMS = Object.freeze({
  enable_bilateral: DEFAULT_PARAMS.enable_bilateral,
  bilateral_d: DEFAULT_PARAMS.bilateral_d,
  sigma_color: DEFAULT_PARAMS.sigma_color,
  sigma_space: DEFAULT_PARAMS.sigma_space,
  enable_clahe: DEFAULT_PARAMS.enable_clahe,
  clahe_clip: DEFAULT_PARAMS.clahe_clip,
  clahe_grid: DEFAULT_PARAMS.clahe_grid,
  noise_sigma: DEFAULT_PARAMS.noise_sigma,
  blur_kernel: DEFAULT_PARAMS.blur_kernel,
  brightness_shift: DEFAULT_PARAMS.brightness_shift,
  rotate_deg: DEFAULT_PARAMS.rotate_deg,
});

const initialSource = Object.freeze({
  type: "scene",
  sceneId: null,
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
    return { source: nextSource };
  });
}

export function setParams(patch) {
  update((current) => ({
    params: { ...current.params, ...patch },
  }));
}

export function resetImageParams() {
  update((current) => ({
    params: {
      ...current.params,
      ...DEFAULT_IMAGE_PARAMS,
    },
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
