import { postProcessFile } from "../lib/apiClient.js";
import { getState, setResult, setSource, update } from "./appState.js";
import { showToast } from "../components/toast.js";

let latestRun = 0;

export function isImageFile(file) {
  return file && (file.type ? /^image\/(jpeg|png|webp|bmp)$/i.test(file.type)
    : /\.(jpe?g|png|webp|bmp)$/i.test(file.name));
}

export function selectFile(file, { origin = "file", run = true, label = "" } = {}) {
  if (!isImageFile(file)) {
    showToast("Tệp không hợp lệ. Vui lòng chọn ảnh JPG/PNG/WebP/BMP.", { type: "error" });
    return null;
  }

  latestRun++;
  const objectUrl = URL.createObjectURL(file);
  setSource({
    type: "upload",

    file,
    label: label || file.name || "Ảnh tải lên",
    previewUrl: objectUrl,
    objectUrl,
    origin,
  });
  return run ? runCurrent() : null;
}

export async function runCurrent() {
  const { source, params } = getState();
  if (!source.file) return null;
  const id = ++latestRun;
  update({ running: true, lastError: "" });
  try {
    const result = await postProcessFile(source.file, params);
    if (id !== latestRun || source !== getState().source) return null;
    setResult({ ...result, params });
    return result;
  } catch (error) {
    if (id !== latestRun || source !== getState().source) return null;
    setResult(null);
    update({ lastError: error.message });
    showToast(error.message, { type: "error" });
    return null;
  } finally {
    if (id === latestRun) update({ running: false });
  }
}
