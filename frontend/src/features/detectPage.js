/**
 * Page 1 · Nhận diện biển báo (#detect)
 */

import { initCameraCapture } from "../components/cameraCapture.js";
import { createDetectionOverlay } from "../components/boxOverlay.js";
import { escapeHtml, renderDetections, detectionSummary } from "../components/detectionLedger.js";
import { showToast } from "../components/toast.js";
import {
  getState,
  setParams,
  setSelectedStage,
  subscribe,
} from "../core/appState.js";
import { runCurrent, selectFile, selectScene } from "../core/runner.js";

function modeLabel(mode) {
  if (mode === "yolo") return "YOLO";
  if (mode === "opencv") return "OpenCV Baseline";
  return "Hybrid";
}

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
  const sampleGrid = $("detectSampleGrid");
  const sampleCount = $("sampleCountBadge");
  const modeSelect = $("detectMode");
  const profileSelect = $("detectProfile");
  const confSlider = $("detectConf");
  const confValue = $("detectConfValue");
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

  let lastSamples = null;
  let lastResultRef = null;
  let autoRunTimer = null;

  initCameraCapture({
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
    if (source.type === "upload") {
      if (source.origin === "camera") return "Camera";
      if (source.origin === "paste") return "Clipboard";
      if (source.origin === "catalog") return "Mẫu QCVN";
      return "Tệp ảnh";
    }
    return "Cảnh mẫu";
  }

  function renderSource(state) {
    const source = state.source;
    const name = source.label || "Chọn ảnh hoặc cảnh mẫu";
    const preview = state.lastResult?.stages?.[0]?.image_url || source.previewUrl || "";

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

    sampleGrid?.querySelectorAll(".sample-thumb").forEach((button) => {
      const index = Number(button.dataset.sceneIndex);
      const scene = lastSamples?.[index];
      const active = source.type === "scene" && scene && scene.id === source.sceneId;
      button.setAttribute("aria-pressed", String(Boolean(active)));
    });
  }

  function renderSamples(state) {
    const cards = state.bootstrap?.sample_cards || [];
    if (lastSamples === state.bootstrap?.sample_cards) {
      renderSource(state);
      return;
    }
    lastSamples = state.bootstrap?.sample_cards || null;

    if (!sampleGrid) return;
    sampleGrid.innerHTML = cards
      .map(
        (scene, index) => `
        <button type="button" class="sample-thumb" data-scene-index="${index}" aria-pressed="false" title="${escapeHtml(scene.title)} (${escapeHtml(scene.condition)})">
          <img src="${scene.thumb_url}" alt="${escapeHtml(scene.title)}">
          <span class="sample-thumb-caption">${escapeHtml(scene.title)}</span>
        </button>
      `
      )
      .join("");

    sampleGrid.querySelectorAll(".sample-thumb").forEach((button) => {
      button.addEventListener("click", () => {
        const scene = cards[Number(button.dataset.sceneIndex)];
        if (!scene) return;
        showToast(`Đang nhận diện cảnh: ${scene.title}`, { type: "info", timeout: 2200 });
        selectScene(scene);
      });
    });

    if (sampleCount) sampleCount.textContent = `${cards.length} cảnh`;
    renderSource(state);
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
      if (detectionList) renderDetections([], detectionList);
      detectionOverlay.clear();
      return;
    }

    if (result !== lastResultRef) {
      lastResultRef = result;
      if (detectionList) renderDetections(result.detections || [], detectionList, result.inference);
    }

    const detections = result.detections || [];
    const s4 = result.stages?.[4];
    if (resultImage && s4?.image_url) {
      resultImage.src = s4.image_url;
      resultImage.hidden = false;
      if (resultEmpty) resultEmpty.hidden = true;
    }

    if (resultCaption) {
      resultCaption.textContent = `${modeLabel(result.detector_mode)} · ${Number(result.timing?.total_ms || 0).toFixed(1)} ms`;
    }
    if (resultInfo) {
      const resolution = result.resolution || { width: 0, height: 0 };
      const inf = result.inference || {};
      const device = inf.detector_device ? ` · ${inf.detector_device}` : "";
      const fallback = inf.fallback_used ? " · CPU fallback" : "";
      resultInfo.textContent = `${resolution.width} × ${resolution.height} · ${detections.length} ROI · ${result.metrics?.psnr_clahe_db ?? "—"} dB PSNR${device}${fallback}`;
    }
    if (resultMode) resultMode.textContent = result.engine_mode || "";
    const summary = detectionSummary(detections);
    if (countBadge) countBadge.textContent = `${summary.total} vùng · ${summary.verified} xác minh · ${summary.pending} cần kiểm tra`;
    if (ledgerCount) ledgerCount.textContent = `${summary.total} vùng · ${summary.verified} xác minh`;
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

    if (runBtn) runBtn.disabled = false;
    if (runLabel) runLabel.textContent = "Thực thi";
    if (loading) loading.hidden = true;

    if (state.lastError) {
      setStatus("error", "Có lỗi xử lý");
      if (runNote) {
        runNote.textContent = state.lastError;
        runNote.classList.add("is-error");
      }
    } else if (state.lastResult) {
      const inf = state.lastResult.inference || {};
      const inferenceError = inf.errors?.length
        ? ` · Lỗi suy luận: ${inf.errors[0]}${inf.fallback_used ? " (đã chuyển CPU)" : ""}`
        : "";
      setStatus(inf.status === "error" ? "error" : "ok", inf.status === "error" ? "Lỗi suy luận" : "Hoàn tất");
      if (runNote) {
        const context = state.lastResult.board ? "Bảng minh họa · " : "";
        const summary = detectionSummary(state.lastResult.detections || []);
        runNote.textContent = `${context}${summary.total} vùng phát hiện · ${summary.verified} xác minh · ${summary.pending} cần kiểm tra trong ${Number(state.lastResult.timing?.total_ms || 0).toFixed(1)} ms${inferenceError}`;
        runNote.classList.toggle("is-error", Boolean(inf.errors?.length));
      }
    } else if (state.health.online === false) {
      setStatus("error", "Mất kết nối API");
      if (runNote) {
        runNote.textContent = "Không kết nối được tới /api/v1/health. Kiểm tra backend rồi tải lại trang.";
        runNote.classList.add("is-error");
      }
    } else {
      setStatus("", "Sẵn sàng");
      if (runNote) {
        runNote.textContent = "Sẵn sàng. Thay đổi phương pháp hoặc conf sẽ tự động cập nhật kết quả.";
        runNote.classList.remove("is-error");
      }
    }
  }

  function syncControls(state) {
    if (modeSelect) modeSelect.value = state.params.detector_mode || "yolo";
    if (profileSelect) profileSelect.value = state.params.detector_profile || "c2";
    if (confSlider) confSlider.value = String(state.params.yolo_conf ?? 0.35);
    if (confValue) confValue.textContent = Number(state.params.yolo_conf ?? 0.35).toFixed(2);
  }

  function renderAll(state) {
    syncControls(state);
    renderSamples(state);
    renderResult(state);
    renderStatus(state);
  }

  function updateParamsFromControls() {
    setParams({
      detector_mode: modeSelect?.value || "yolo",
      detector_profile: profileSelect?.value || "c2",
      yolo_conf: Number(confSlider?.value || 0.35),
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

  function scheduleAutoRun(delay = 0) {
    if (autoRunTimer) window.clearTimeout(autoRunTimer);
    const state = getState();
    if (!state.source.file && !state.source.sceneId) return;
    autoRunTimer = window.setTimeout(() => {
      autoRunTimer = null;
      if (getState().running) return;
      runCurrent({ reason: "auto-params" });
    }, delay);
  }

  modeSelect?.addEventListener("change", () => {
    updateParamsFromControls();
    scheduleAutoRun(0);
  });

  profileSelect?.addEventListener("change", () => {
    updateParamsFromControls();
    scheduleAutoRun(0);
  });

  confSlider?.addEventListener("input", () => {
    if (confValue) confValue.textContent = Number(confSlider.value).toFixed(2);
    updateParamsFromControls();
    scheduleAutoRun(360);
  });

  confSlider?.addEventListener("change", () => {
    updateParamsFromControls();
    scheduleAutoRun(0);
  });

  runBtn?.addEventListener("click", runDetection);

  pipelineLink?.addEventListener("click", () => {
    setSelectedStage(4);
  });

  downloadBtn?.addEventListener("click", () => {
    const result = getState().lastResult;
    const s4 = result?.stages?.[4];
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
    onEnter() {
      renderAll(getState());
    },
  };
}
