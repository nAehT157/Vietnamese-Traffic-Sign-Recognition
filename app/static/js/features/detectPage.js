/**
 * Page 1 · Nhận diện biển báo (#detect)
 */

import { initCameraCapture } from "../components/cameraCapture.js";
import { createDetectionOverlay } from "../components/boxOverlay.js";
import { renderDetections, detectionSummary } from "../components/detectionLedger.js";
import { showToast } from "../components/toast.js";
import {
  getState,
  modelInputUrl,
  paramsChanged,
  setParams,
  setSelectedStage,
  subscribe,
} from "../core/appState.js";
import { runCurrent, selectFile } from "../core/runner.js";

export function initDetectPage() {
  const $ = (id) => document.getElementById(id);

  const page = $("page-detect");
  const dropZone = $("detectDropZone");
  const sourceImage = $("detectSourceImage");
  const uploadEmpty = $("detectUploadEmpty");
  const sourceChip = $("detectSourceChip");
  const sourceName = $("detectSourceName");
  const sourceResolution = $("detectSourceResolution");
  const fileInput = $("detectFileInput");
  const chooseBtn = $("detectChooseBtn");
  const confSlider = $("detectConf");
  const confValue = $("detectConfValue");
  const iouSlider = $("detectIou");
  const iouValue = $("detectIouValue");
  const runBtn = $("detectRunBtn");
  const runLabel = $("detectRunLabel");
  const runNote = $("detectRunNote");
  const statusChip = $("detectStatusChip");
  const statusDot = $("detectStatusDot");
  const statusText = $("detectStatusText");
  const resultImage = $("detectResultImage");
  const resultEmpty = $("detectEmptyState");
  const loading = $("detectLoading");
  const resultCaption = $("detectResultCaption");
  const resultInfo = $("detectResultInfo");
  const resultMode = $("detectResultMode");
  const countBadge = $("detectCountBadge");
  const ledgerCount = $("detectLedgerCount");
  const detectionList = $("detectDetectionList");
  const downloadBtn = $("detectDownloadBtn");
  const pipelineLink = $("detectToPipelineLink");
  const viewerFrame = $("detectViewerFrame");
  const boxOverlay = $("detectBoxOverlay");
  const detectionOverlay = createDetectionOverlay({
    frame: viewerFrame,
    image: resultImage,
    overlay: boxOverlay,
    list: detectionList,
  });

  let lastResultRef = null;

  const camera = initCameraCapture({
    onCapture: (file) => {
      showToast("Đã chụp khung hình từ camera.", { type: "success", timeout: 2400 });
      selectFile(file, { origin: "camera" });
    },
  });

  function setStatus(state, text) {
    if (statusChip) statusChip.dataset.state = state;
    if (statusDot) statusDot.dataset.state = state;
    if (statusText) statusText.textContent = text;
  }

  function sourceChipLabel(source) {
    if (source.file) {
      if (source.origin === "camera") return "Camera";
      if (source.origin === "paste") return "Clipboard";
      return "Tệp ảnh";
    }
    return "Chưa chọn ảnh";
  }

  function renderSource(state) {
    const source = state.source;
    const name = source.label || "Chưa chọn ảnh";
    const preview = source.previewUrl || "";

    if (sourceImage) {
      if (preview) {
        sourceImage.src = preview;
        sourceImage.hidden = false;
        if (uploadEmpty) uploadEmpty.hidden = true;
      } else {
        sourceImage.removeAttribute("src");
        sourceImage.hidden = true;
        if (uploadEmpty) uploadEmpty.hidden = false;
      }
    }

    if (sourceChip) sourceChip.textContent = sourceChipLabel(source);
    if (sourceName) sourceName.textContent = name;

    if (sourceResolution) {
      const result = state.lastResult;
      sourceResolution.textContent = result?.resolution
        ? `${result.resolution.width} × ${result.resolution.height}`
        : "";
    }

  }

  function renderResult(state) {
    const result = state.lastResult;

    if (!result) {
      lastResultRef = null;
      if (resultImage) {
        resultImage.removeAttribute("src");
        resultImage.hidden = true;
      }
      if (resultEmpty) resultEmpty.hidden = false;
      if (resultCaption) resultCaption.textContent = "Chưa chạy nhận diện";
      if (resultInfo) resultInfo.textContent = "Chưa có kết quả";
      if (resultMode) resultMode.textContent = "";
      if (countBadge) countBadge.textContent = "0 biển báo";
      if (ledgerCount) ledgerCount.textContent = "0 biển báo";
      if (downloadBtn) downloadBtn.disabled = true;
      if (detectionList) detectionList.textContent = "Chưa có kết quả.";
      detectionOverlay.clear();
      return;
    }

    if (result !== lastResultRef) {
      lastResultRef = result;
      if (detectionList) renderDetections(result.detections || [], detectionList, result.inference);
    }

    const detections = result.detections || [];
    const s4 = { image_url: result.annotated_url };
    if (resultImage && s4?.image_url) {
      resultImage.src = result.sahi ? state.source.previewUrl : modelInputUrl(result, state.source);
      resultImage.hidden = false;
      if (resultEmpty) resultEmpty.hidden = true;
    }

    if (resultCaption) {
      resultCaption.textContent = `YOLO11m · ${Number(result.timing?.total_ms || 0).toFixed(1)} ms`;
    }
    if (resultInfo) {
      const resolution = result.resolution || { width: 0, height: 0 };
      resultInfo.textContent = `${resolution.width} × ${resolution.height} · ${detections.length} biển báo`;
    }
    if (resultMode) resultMode.textContent = result.params.experiment + " · YOLO11m";
    const summary = detectionSummary(detections);
    if (countBadge) countBadge.textContent = `${summary.total} biển báo`;
    if (ledgerCount) ledgerCount.textContent = `${summary.total} biển báo`;
    if (downloadBtn) downloadBtn.disabled = !s4?.image_url;
    detectionOverlay.sync(detections, result.resolution);
  }

  function renderStatus(state) {
    if (state.running) {
      setStatus("pending", "Đang nhận diện…");
      if (runBtn) runBtn.disabled = true;
      if (runLabel) runLabel.textContent = "Đang nhận diện…";
      if (loading) loading.hidden = false;
      if (runNote) {
        runNote.textContent = "Đang gửi ảnh tới POST /api/v1/process…";
        runNote.classList.remove("is-error");
      }
      return;
    }

    if (runBtn) runBtn.disabled = !state.source.file || !state.health.yolo_loaded;
    if (runLabel) runLabel.textContent = "Thực thi";
    if (loading) loading.hidden = true;

    if (state.lastError) {
      setStatus("error", "Có lỗi xử lý");
      if (runNote) {
        runNote.textContent = state.lastError;
        runNote.classList.add("is-error");
      }
    } else if (state.lastResult) {
      const applied = state.lastResult.params;
      const changed = paramsChanged(applied, state.params);
      setStatus(changed ? "pending" : "ok", changed ? "Cần chạy lại" : "Hoàn tất");
      if (runNote) {
        runNote.textContent = `${state.lastResult.detections.length} biển báo · ${Number(state.lastResult.timing?.total_ms || 0).toFixed(1)} ms`;
        runNote.classList.remove("is-error");
      }
    } else if (state.health.error) {
      setStatus("error", "Chưa sẵn sàng");
      if (runNote) {
        runNote.textContent = state.health.error;
        runNote.classList.add("is-error");
      }
    } else {
      setStatus("", "Sẵn sàng");
      if (runNote) {
        runNote.textContent = "Chọn ảnh để nhận diện.";
        runNote.classList.remove("is-error");
      }
    }
  }

  function syncControls(state) {
    if (confSlider) confSlider.value = String(state.params.yolo_conf ?? 0.25);
    if (confValue) confValue.textContent = Number(state.params.yolo_conf ?? 0.25).toFixed(2);
    if (iouSlider) iouSlider.value = String(state.params.yolo_iou ?? 0.70);
    if (iouValue) iouValue.textContent = Number(state.params.yolo_iou ?? 0.70).toFixed(2);
  }

  function renderAll(state) {
    $("detectExperiment").textContent = state.params.experiment;
    syncControls(state);
    renderSource(state);
    renderResult(state);
    renderStatus(state);
  }

  function updateParamsFromControls() {
    setParams({
      yolo_conf: Number(confSlider?.value ?? 0.25),
      yolo_iou: Number(iouSlider?.value ?? 0.70),
    });
  }

  function runDetection() {
    if (getState().running) return null;
    updateParamsFromControls();
    return runCurrent({ reason: "detect" });
  }

  chooseBtn?.addEventListener("click", () => fileInput?.click());

  fileInput?.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (file) selectFile(file, { origin: "file" });
  });

  dropZone?.addEventListener("click", (event) => {
    if (event.target.closest("button")) return;
    fileInput?.click();
  });

  dropZone?.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput?.click();
    }
  });

  dropZone?.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragging");
  });

  dropZone?.addEventListener("dragleave", () => {
    dropZone.classList.remove("is-dragging");
  });

  dropZone?.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
    const file = event.dataTransfer?.files?.[0];
    if (file) selectFile(file, { origin: "file" });
  });

  document.addEventListener("paste", (event) => {
    if (page.hidden) return;
    const items = event.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type?.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          event.preventDefault();
          const named = new File([file], file.name || "clipboard-image.png", {
            type: file.type || "image/png",
          });
          selectFile(named, { origin: "paste" });
          break;
        }
      }
    }
  });

  document.addEventListener("keydown", (event) => {
    if (page.hidden) return;
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      if (document.getElementById("cameraDialog")?.open) return;
      event.preventDefault();
      runDetection();
    }
  });

  confSlider?.addEventListener("input", updateParamsFromControls);
  iouSlider?.addEventListener("input", updateParamsFromControls);

  runBtn?.addEventListener("click", runDetection);

  pipelineLink?.addEventListener("click", () => {
    setSelectedStage(4);
  });

  downloadBtn?.addEventListener("click", () => {
    const result = getState().lastResult;
    const s4 = { image_url: result?.annotated_url };
    if (!s4?.image_url) return;
    const state = getState();
    const base =
      state.source.label?.replace(/\.[^.]+$/, "").replace(/[^\w.-]+/g, "_") || "vn-tsr";
    const link = document.createElement("a");
    link.href = s4.image_url;
    link.download = `${base}_s4.jpg`;
    document.body.append(link);
    link.click();
    link.remove();
  });

  const platform = navigator.userAgentData?.platform || navigator.platform || "";
  if (/Mac/i.test(platform) && $("detectShortcut")) {
    $("detectShortcut").textContent = "⌘+Enter";
  }

  subscribe(renderAll);
  renderAll(getState());

  return {
    onLeave() { camera?.close(); },
    onEnter() {
      renderAll(getState());
    },
  };
}
