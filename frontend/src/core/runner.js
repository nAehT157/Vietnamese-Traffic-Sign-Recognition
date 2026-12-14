/**
 * Central runner: every page triggers recognition through this module so the
 * shared state always contains the same image, params and latest S0–S4 result.
 */

import { postProcessFile, postProcessPayload } from "../lib/apiClient.js";
import {
  getState,
  resetImageParams,
  setError,
  setParams,
  setResult,
  setRunning,
  setSource,
  update,
} from "./appState.js";
import { showToast } from "../components/toast.js";

let latestRun = 0;

const IMAGE_EXTENSION = /\.(jpe?g|png|webp|bmp)$/i;

export function isImageFile(file) {
  if (!file) return false;
  if (file.type && file.type.startsWith("image/")) return true;
  return IMAGE_EXTENSION.test(file.name || "");
}

export function selectScene(scene, { run = true } = {}) {
  if (!scene?.id) return null;
  setSource({
    type: "scene",
    sceneId: scene.id,
    file: null,
    label: scene.title || `Cảnh ${scene.id}`,
    previewUrl: scene.thumb_url || "",
    objectUrl: "",
    origin: "scene",
  });
  // Sample scenes are rendered QCVN graphics; keep the hybrid matcher there.
  setParams({ detector_mode: "hybrid" });
  update({ lastResult: null, lastError: "" });

  if (!run) return null;
  return runCurrent({ reason: "scene" });
}

export function selectFile(file, { origin = "file", run = true, label = "" } = {}) {
  if (!isImageFile(file)) {
    showToast("Tệp không hợp lệ. Vui lòng chọn ảnh JPG/PNG/WebP/BMP.", { type: "error" });
    return null;
  }

  const objectUrl = URL.createObjectURL(file);
  setSource({
    type: "upload",
    sceneId: null,
    file,
    label: label || file.name || "Ảnh tải lên",
    previewUrl: objectUrl,
    objectUrl,
    origin,
  });
  // Real photos from disk/camera/clipboard use the pure YOLO + QCVN257 +
  // RapidOCR path; the OpenCV NCC branch stays for generated catalog/sample
  // graphics where it was tuned.
  if (["file", "camera", "paste"].includes(origin)) {
    setParams({ detector_mode: "yolo" });
  }
  update({ lastResult: null, lastError: "" });

  if (!run) return null;
  return runCurrent({ reason: origin });
}

export async function runCurrent({ reason = "manual" } = {}) {
  const state = getState();
  const source = state.source;

  if (!source.file && !source.sceneId) {
    const message = "Chưa có ảnh đầu vào. Hãy chọn ảnh hoặc cảnh mẫu QCVN.";
    update({ lastError: message });
    showToast(message, { type: "error" });
    return null;
  }

  const runId = ++latestRun;
  setRunning(true);
  setError("");
  update({ lastStartedReason: reason });

  try {
    const params = { ...state.params };
    let result;

    if (source.type === "upload" && source.file) {
      result = await postProcessFile(source.file, params);
    } else if (source.sceneId) {
      result = await postProcessPayload({ scene_id: source.sceneId, params });
    } else {
      throw new Error("Không xác định được nguồn ảnh cho POST /api/v1/process.");
    }

    if (runId !== latestRun) return null;

    setResult(result);
    setRunning(false);
    return result;
  } catch (err) {
    if (runId !== latestRun) return null;
    const message = err?.message || "Không xử lý được ảnh.";
    update({ running: false, lastError: message });
    showToast(`Lỗi xử lý ảnh: ${message}`, { type: "error" });
    return null;
  }
}

export async function resetImageParametersAndRun() {
  resetImageParams();
  return runCurrent({ reason: "reset" });
}
