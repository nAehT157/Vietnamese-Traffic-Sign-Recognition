/**
 * YOLO Weights (.pt) Manager Feature Module.
 */

import { loadNamedYoloModel, uploadYoloWeightsFile } from "../lib/apiClient.js";

export function initModelManager({ onModelUpdated }) {
  const detectorModeSelect = document.getElementById("detectorModeSelect");
  const yoloModelStatusBox = document.getElementById("yoloModelStatusBox");
  const uploadPtBtn = document.getElementById("uploadPtBtn");
  const ptFileInput = document.getElementById("ptFileInput");
  const loadBaseYoloBtn = document.getElementById("loadBaseYoloBtn");

  uploadPtBtn.addEventListener("click", () => ptFileInput.click());

  ptFileInput.addEventListener("change", async () => {
    if (!ptFileInput.files || !ptFileInput.files[0]) return;
    const file = ptFileInput.files[0];
    yoloModelStatusBox.textContent = `Đang nạp trọng số ${file.name}...`;
    try {
      const data = await uploadYoloWeightsFile(file);
      yoloModelStatusBox.textContent = data.message || "Đã nạp trọng số.";
      if (data.ok) {
        detectorModeSelect.value = "yolo";
        onModelUpdated(true);
      }
    } catch (err) {
      yoloModelStatusBox.textContent = `Lỗi kết nối khi nạp mô hình: ${err.message}`;
    }
  });

  loadBaseYoloBtn.addEventListener("click", async () => {
    loadBaseYoloBtn.disabled = true;
    yoloModelStatusBox.textContent = "Đang nạp lại trọng số best.pt...";
    try {
      const data = await loadNamedYoloModel("best.pt");
      yoloModelStatusBox.textContent = data.message || "Đã nạp best.pt.";
      if (data.ok) {
        detectorModeSelect.value = "yolo";
        onModelUpdated(true);
      }
    } catch (err) {
      yoloModelStatusBox.textContent = `Không nạp được best.pt: ${err.message}`;
    } finally {
      loadBaseYoloBtn.disabled = false;
    }
  });

  return {
    syncInitialStatus(yoloLoaded, yoloPath, numClasses) {
      if (yoloLoaded && yoloPath) {
        const clsSuffix = numClasses ? ` (${numClasses} lớp QCVN)` : "";
        yoloModelStatusBox.textContent = `Đã nạp trọng số YOLO: ${yoloPath}${clsSuffix}`;
      }
    },
  };
}
