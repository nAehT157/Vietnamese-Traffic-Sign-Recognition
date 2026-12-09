/**
 * Static-Image Pipeline Lab Feature Module:
 * Upload/Drag-Drop/Paste Image, Parameter Sliders, Specimen Shelf & Stage Comparison.
 */

import { renderDetections, escapeHtml } from "../components/detectionLedger.js";
import { renderHistogramSvg } from "../components/histogramChart.js";
import { postProcessFile, postProcessPayload } from "../lib/apiClient.js";

export function initPipelineLab() {
  const state = {
    sourceMode: "scene",
    activeSceneId: "urban_no_entry_speed",
    uploadedFile: null,
    yoloAvailable: false,
    userOverrodeMode: false,
    selectedStageIndex: 4,
    lastResult: null,
    debounceTimer: null,
    runCounter: 0,
    latestRequest: 0,
  };

  const engineStatusText = document.getElementById("engineStatusText");
  const engineStatusPill = document.getElementById("engineStatusPill");
  const latencyPill = document.getElementById("latencyPill");
  const stageNodes = document.querySelectorAll(".stage-node");
  const filmFrames = document.querySelectorAll(".film-frame");

  const uploadDropZone = document.getElementById("uploadDropZone");
  const labPanel = document.getElementById("view-lab");
  const runPipelineBtn = document.getElementById("runPipelineBtn");
  const runPipelineLabel = document.getElementById("runPipelineLabel");
  const chooseImageBtn = document.getElementById("chooseImageBtn");
  const imageFileInput = document.getElementById("imageFileInput");
  const currentSourceLabel = document.getElementById("currentSourceLabel");
  const sourcePreview = document.getElementById("sourcePreview");
  const sourcePreviewImg = new Image(64, 44);
  sourcePreviewImg.id = "sourcePreviewImg";
  sourcePreviewImg.alt = "";
  const sourceResolution = document.getElementById("sourceResolution");
  const resetParamsBtn = document.getElementById("resetParamsBtn");
  const specimenGrid = document.getElementById("specimenGrid");
  const downloadResultBtn = document.getElementById("downloadResultBtn");

  const detectorModeSelect = document.getElementById("detectorModeSelect");
  const yoloConfSlider = document.getElementById("yoloConfSlider");
  const yoloImgszSelect = document.getElementById("yoloImgszSelect");
  const agnosticNmsChk = document.getElementById("agnosticNmsChk");

  const enableBilateralChk = document.getElementById("enableBilateralChk");
  const bilateralDSlider = document.getElementById("bilateralDSlider");
  const sigmaColorSlider = document.getElementById("sigmaColorSlider");
  const sigmaSpaceSlider = document.getElementById("sigmaSpaceSlider");
  const enableClaheChk = document.getElementById("enableClaheChk");
  const claheClipSlider = document.getElementById("claheClipSlider");
  const claheGridSlider = document.getElementById("claheGridSlider");

  const noiseSlider = document.getElementById("noiseSlider");
  const blurSlider = document.getElementById("blurSlider");
  const brightnessSlider = document.getElementById("brightnessSlider");
  const rotateSlider = document.getElementById("rotateSlider");

  const opticalLoading = document.getElementById("opticalLoading");
  const curtainBeforeImg = document.getElementById("curtainBeforeImg");
  const curtainAfterImg = document.getElementById("curtainAfterImg");
  const curtainRightBadge = document.getElementById("curtainRightBadge");
  const sideBeforeImg = document.getElementById("sideBeforeImg");
  const sideAfterImg = document.getElementById("sideAfterImg");
  const stageRationaleText = document.getElementById("stageRationaleText");
  const degradationBanner = document.getElementById("degradationBanner");
  const degradationBannerText = document.getElementById("degradationBannerText");

  const metricLuminance = document.getElementById("metricLuminance");
  const metricContrast = document.getElementById("metricContrast");
  const metricPsnr = document.getElementById("metricPsnr");
  const metricEntropy = document.getElementById("metricEntropy");
  const histogramSvg = document.getElementById("histogramSvg");
  const detectedCountBadge = document.getElementById("detectedCountBadge");
  const detectionList = document.getElementById("detectionList");

  function setYoloAvailable(available) {
    state.yoloAvailable = Boolean(available);
  }

  function readParams() {
    return {
      detector_mode: detectorModeSelect.value,
      yolo_conf: parseFloat(yoloConfSlider.value),
      yolo_iou: 0.45,
      yolo_imgsz: parseInt(yoloImgszSelect.value, 10) || 640,
      agnostic_nms: agnosticNmsChk.checked,
      enable_bilateral: enableBilateralChk.checked,
      bilateral_d: parseInt(bilateralDSlider.value, 10),
      sigma_color: parseFloat(sigmaColorSlider.value),
      sigma_space: parseFloat(sigmaSpaceSlider.value),
      enable_clahe: enableClaheChk.checked,
      clahe_clip: parseFloat(claheClipSlider.value),
      clahe_grid: parseInt(claheGridSlider.value, 10),
      noise_sigma: parseFloat(noiseSlider.value),
      blur_kernel: parseInt(blurSlider.value, 10),
      brightness_shift: parseFloat(brightnessSlider.value),
      rotate_deg: parseFloat(rotateSlider.value),
    };
  }

  function syncSliderLabels() {
    document.getElementById("yoloConfVal").textContent = parseFloat(yoloConfSlider.value).toFixed(2);
    document.getElementById("bilateralDVal").textContent = bilateralDSlider.value;
    document.getElementById("sigmaColorVal").textContent = sigmaColorSlider.value;
    document.getElementById("sigmaSpaceVal").textContent = sigmaSpaceSlider.value;
    document.getElementById("claheClipVal").textContent = parseFloat(claheClipSlider.value).toFixed(1);
    document.getElementById("claheGridVal").textContent = `${claheGridSlider.value}×${claheGridSlider.value}`;
    document.getElementById("noiseVal").textContent = parseFloat(noiseSlider.value).toFixed(1);
    document.getElementById("blurVal").textContent = `${blurSlider.value}×${blurSlider.value}`;
    const b = parseInt(brightnessSlider.value, 10);
    document.getElementById("brightnessVal").textContent = b > 0 ? `+${b}` : String(b);
    const r = parseInt(rotateSlider.value, 10);
    document.getElementById("rotateVal").textContent = r > 0 ? `+${r}°` : `${r}°`;
  }

  function scheduleRun(delayMs = 130) {
    syncSliderLabels();
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => runPipeline(), delayMs);
  }

  document.querySelectorAll(".param-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const grp = tab.dataset.paramGroup;
      document.querySelectorAll(".param-tab").forEach((t) =>
        t.setAttribute("aria-selected", String(t === tab))
      );
      document.getElementById("paramGroupPreprocess").hidden = grp !== "preprocess";
      document.getElementById("paramGroupRobustness").hidden = grp !== "robustness";
    });
  });

  [
    yoloConfSlider,
    bilateralDSlider,
    sigmaColorSlider,
    sigmaSpaceSlider,
    claheClipSlider,
    claheGridSlider,
    noiseSlider,
    blurSlider,
    brightnessSlider,
    rotateSlider,
  ].forEach((el) => el.addEventListener("input", () => scheduleRun(140)));

  detectorModeSelect.addEventListener("change", () => {
    state.userOverrodeMode = true;
    scheduleRun(20);
  });

  [yoloImgszSelect, agnosticNmsChk, enableBilateralChk, enableClaheChk].forEach((el) =>
    el.addEventListener("change", () => scheduleRun(20))
  );

  resetParamsBtn.addEventListener("click", () => {
    state.userOverrodeMode = false;
    detectorModeSelect.value =
      state.sourceMode === "upload" && state.yoloAvailable ? "yolo" : "hybrid";
    yoloConfSlider.value = "0.45";
    yoloImgszSelect.value = "640";
    agnosticNmsChk.checked = true;
    enableBilateralChk.checked = true;
    bilateralDSlider.value = "5";
    sigmaColorSlider.value = "40";
    sigmaSpaceSlider.value = "40";
    enableClaheChk.checked = true;
    claheClipSlider.value = "2.0";
    claheGridSlider.value = "8";
    noiseSlider.value = "0";
    blurSlider.value = "1";
    brightnessSlider.value = "0";
    rotateSlider.value = "0";
    scheduleRun(10);
  });

  runPipelineBtn.addEventListener("click", () => {
    state.runCounter += 1;
    runPipelineBtn.dataset.runs = String(state.runCounter);
    runPipeline();
  });

  downloadResultBtn.addEventListener("click", () => {
    const s4 = state.lastResult?.stages?.[4];
    if (!s4?.image_url) return;
    const link = document.createElement("a");
    link.href = s4.image_url;
    const baseName = state.uploadedFile?.name?.replace(/\.[^.]+$/, "") || state.activeSceneId || "result";
    link.download = `vn-tsr_${baseName}_s4.jpg`;
    link.click();
  });

  if (navigator.platform.startsWith("Mac")) {
    document.getElementById("runShortcutHint").textContent = "⌘+Enter";
  }

  document.addEventListener("keydown", (event) => {
    const focusedTag = document.activeElement?.tagName;
    const isEditing = focusedTag === "INPUT" || focusedTag === "SELECT" || focusedTag === "TEXTAREA";
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !isEditing && !labPanel.hidden && !runPipelineBtn.disabled) {
      event.preventDefault();
      runPipelineBtn.click();
    }
  });

  // Support Ctrl+V pasting static images directly from clipboard
  document.addEventListener("paste", (event) => {
    if (labPanel.hidden) return;
    const items = event.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          event.preventDefault();
          const namedFile = new File([file], file.name || "clipboard-image.png", { type: file.type });
          handleUploadedFile(namedFile);
          break;
        }
      }
    }
  });

  chooseImageBtn.addEventListener("click", () => imageFileInput.click());

  imageFileInput.addEventListener("change", () => {
    if (imageFileInput.files && imageFileInput.files[0]) {
      handleUploadedFile(imageFileInput.files[0]);
    }
  });

  uploadDropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadDropZone.classList.add("drag-over");
  });
  uploadDropZone.addEventListener("dragleave", () => uploadDropZone.classList.remove("drag-over"));
  uploadDropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadDropZone.classList.remove("drag-over");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleUploadedFile(e.dataTransfer.files[0]);
    }
  });

  function handleUploadedFile(file) {
    state.sourceMode = "upload";
    state.uploadedFile = file;
    // Automatically prefer pure YOLO on real uploaded photos to avoid OpenCV background false positives
    if (state.yoloAvailable && !state.userOverrodeMode) {
      detectorModeSelect.value = "yolo";
    }
    currentSourceLabel.textContent = file.name;
    sourcePreviewImg.hidden = true;
    sourceResolution.textContent = "";
    specimenGrid.querySelectorAll(".specimen-cell").forEach((c) => c.setAttribute("aria-pressed", "false"));
    runPipeline();
  }

  function renderSpecimens(sampleCards) {
    specimenGrid.innerHTML = sampleCards
      .map(
        (sc, idx) => `
        <button type="button" class="specimen-cell" data-scene-id="${escapeHtml(sc.id)}" aria-pressed="${idx === 0 ? "true" : "false"}" title="${escapeHtml(sc.title)} (${escapeHtml(sc.condition)})">
          <img src="${sc.thumb_url}" alt="${escapeHtml(sc.title)}">
          <span class="specimen-caption">${escapeHtml(sc.title)}</span>
        </button>
      `
      )
      .join("");

    if (sampleCards.length > 0 && state.sourceMode === "scene") {
      currentSourceLabel.textContent = sampleCards[0].title;
    }

    specimenGrid.querySelectorAll(".specimen-cell").forEach((cell) => {
      cell.addEventListener("click", () => {
        state.sourceMode = "scene";
        state.activeSceneId = cell.dataset.sceneId;
        state.uploadedFile = null;
        if (!state.userOverrodeMode) {
          detectorModeSelect.value = state.yoloAvailable ? "hybrid" : "opencv";
        }
        specimenGrid.querySelectorAll(".specimen-cell").forEach((c) =>
          c.setAttribute("aria-pressed", String(c === cell))
        );
        currentSourceLabel.textContent = cell.querySelector(".specimen-caption").textContent;
        sourcePreviewImg.hidden = true;
        sourceResolution.textContent = "";
        runPipeline();
      });
    });
  }

  function selectStage(index) {
    state.selectedStageIndex = index;
    stageNodes.forEach((btn, idx) => btn.setAttribute("aria-pressed", String(idx === index)));
    filmFrames.forEach((btn, idx) => btn.setAttribute("aria-pressed", String(idx === index)));
    renderSelectedStagePlate();
  }

  stageNodes.forEach((btn) =>
    btn.addEventListener("click", () => selectStage(parseInt(btn.dataset.stageIndex, 10)))
  );
  filmFrames.forEach((btn) =>
    btn.addEventListener("click", () => selectStage(parseInt(btn.dataset.stageIndex, 10)))
  );

  function renderSelectedStagePlate() {
    if (!state.lastResult) return;
    const s0 = state.lastResult.stages[0];
    const active = state.lastResult.stages[state.selectedStageIndex] || state.lastResult.stages[4];

    curtainBeforeImg.src = s0.image_url;
    curtainAfterImg.src = active.image_url;
    sideBeforeImg.src = s0.image_url;
    sideAfterImg.src = active.image_url;

    curtainRightBadge.textContent = `${active.step_code} · ${active.name}`;
    stageRationaleText.textContent = `${active.step_code} (${active.name}): ${active.rationale}`;
  }

  function applyPipelineResult(data) {
    state.lastResult = data;
    engineStatusText.textContent = data.engine_mode.replace(/\s*\([^)]*\)/g, "");
    engineStatusPill.title = data.engine_mode;
    latencyPill.textContent = `${data.timing.total_ms.toFixed(1)} ms`;
    sourcePreviewImg.src = data.stages[0].image_url;
    if (!sourcePreviewImg.isConnected) sourcePreview.prepend(sourcePreviewImg);
    sourcePreviewImg.hidden = false;
    sourceResolution.textContent = `${data.resolution.width} × ${data.resolution.height}`;

    data.stages.forEach((st, idx) => {
      const chip = document.getElementById(`stageChip${idx}`);
      const sub = document.getElementById(`stageSub${idx}`);
      if (chip) chip.textContent = st.metric_badge;
      if (sub) sub.textContent = st.tech_label;

      const fImg = document.getElementById(`filmImg${idx}`);
      const fTime = document.getElementById(`filmTime${idx}`);
      if (fImg) fImg.src = st.image_url;
      if (fTime) fTime.textContent = `${st.time_ms.toFixed(1)}ms`;
    });

    if (data.applied_degradations && data.applied_degradations.length > 0) {
      degradationBanner.hidden = false;
      degradationBannerText.textContent = `Đang giả lập môi trường khắc nghiệt: ${data.applied_degradations.join(" · ")}`;
    } else {
      degradationBanner.hidden = true;
    }

    metricLuminance.textContent = `${data.metrics.input.mean_luminance} → ${data.metrics.enhanced.mean_luminance}`;
    metricContrast.textContent = `${data.metrics.input.rms_contrast} → ${data.metrics.enhanced.rms_contrast}`;
    metricPsnr.textContent = `${data.metrics.psnr_clahe_db} dB`;
    metricEntropy.textContent = `${data.metrics.enhanced.entropy_bits} bit`;

    renderSelectedStagePlate();
    renderHistogramSvg(histogramSvg, data.histograms);
    renderDetections(data.detections, detectionList);
    detectedCountBadge.textContent = `${data.detections.length} biển báo`;
  }

  async function runPipeline() {
    const request = ++state.latestRequest;
    runPipelineBtn.disabled = true;
    runPipelineBtn.classList.add("is-loading");
    runPipelineBtn.setAttribute("aria-busy", "true");
    runPipelineLabel.textContent = "Đang xử lý...";
    opticalLoading.hidden = false;
    try {
      const params = readParams();
      const data =
        state.sourceMode === "upload" && state.uploadedFile
          ? await postProcessFile(state.uploadedFile, params)
          : await postProcessPayload({ scene_id: state.activeSceneId, params });
      if (request === state.latestRequest) applyPipelineResult(data);
    } catch (err) {
      if (request === state.latestRequest) stageRationaleText.textContent = `Lỗi xử lý ảnh: ${err.message}`;
    } finally {
      if (request === state.latestRequest) {
        runPipelineBtn.disabled = false;
        runPipelineBtn.classList.remove("is-loading");
        runPipelineBtn.removeAttribute("aria-busy");
        runPipelineLabel.textContent = "Thực thi Pipeline";
        opticalLoading.hidden = true;
      }
    }
  }

  syncSliderLabels();

  return {
    setYoloAvailable,
    readParams,
    runPipeline,
    renderSpecimens,
    applyPipelineResult,
  };
}
