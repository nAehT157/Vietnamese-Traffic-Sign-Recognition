/**
 * Page 2 · Phân tích xử lý ảnh S0–S4 (#pipeline)
 * Reads the shared appState so a result from #detect is available immediately.
 */

import { renderHistogramSvg } from "../components/histogramChart.js";
import { createDetectionOverlay } from "../components/boxOverlay.js";
import { initOpticalCurtain } from "../components/opticalCurtain.js";
import {
  getState,
  setParams,
  setSelectedStage,
  subscribe,
} from "../core/appState.js";
import { resetImageParametersAndRun, runCurrent, selectFile } from "../core/runner.js";
import { computeSsim } from "../utils/imageMetrics.js";

function modeLabel(mode) {
  if (mode === "yolo") return "YOLO";
  if (mode === "opencv") return "OpenCV Baseline";
  return "Hybrid";
}

function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

const DEFAULT_STAGE_METRICS = ["RGB", "PSNR", "CLAHE", "HSV", "KQ"];

export function initPipelinePage() {
  const $ = (id) => document.getElementById(id);

  const page = $("page-pipeline");
  const sourceImage = $("pipelineSourceImage");
  const sourceEmpty = $("pipelineSourceEmpty");
  const sourceLabel = $("pipelineSourceLabel");
  const sourceMeta = $("pipelineSourceMeta");
  const changeImageBtn = $("pipelineChangeImageBtn");
  const imageInput = $("pipelineImageInput");

  const controls = {
    noise: $("pNoise"),
    blur: $("pBlur"),
    brightness: $("pBrightness"),
    rotate: $("pRotate"),
    enableBilateral: $("pEnableBilateral"),
    bilateralD: $("pBilateralD"),
    sigmaColor: $("pSigmaColor"),
    sigmaSpace: $("pSigmaSpace"),
    enableClahe: $("pEnableClahe"),
    claheClip: $("pClaheClip"),
    claheGrid: $("pClaheGrid"),
  };

  const stageTabs = [...document.querySelectorAll("#pipelineStageTabs .stage-tab")];
  const stageTitle = $("pipelineStageTitle");
  const rightBadge = $("pipelineRightBadge");
  const techTitle = $("stageTechTitle");
  const techBody = $("stageTechBody");
  const loading = $("pipelineLoading");
  const degradationBanner = $("pipelineDegradationBanner");
  const degradationText = $("pipelineDegradationText");
  const histogram = $("pipelineHistogram");
  const ssimValue = $("metricSsim");
  const dirtyHint = $("pipelineDirtyHint");
  const updateBtn = $("pipelineUpdateBtn");
  const updateLabel = $("pipelineUpdateLabel");
  const resetBtn = $("pipelineResetBtn");

  const beforeImg = $("curtainBeforeImg");
  const afterImg = $("curtainAfterImg");
  const sideBefore = $("sideBeforeImg");
  const sideAfter = $("sideAfterImg");

  initOpticalCurtain();
  const pipelineOverlay = createDetectionOverlay({
    frame: $("curtainStage"),
    image: $("curtainAfterImg"),
    overlay: $("pipelineBoxOverlay"),
    list: null,
  });

  let lastSsimResult = null;
  let ssimValueCache = "";
  let ssimToken = 0;

  function formatSigned(value) {
    const numeric = Number(value);
    return numeric > 0 ? `+${numeric}` : String(numeric);
  }

  function setControlValues(params) {
    if (controls.noise) controls.noise.value = String(params.noise_sigma);
    if (controls.blur) controls.blur.value = String(params.blur_kernel);
    if (controls.brightness) controls.brightness.value = String(params.brightness_shift);
    if (controls.rotate) controls.rotate.value = String(params.rotate_deg);
    if (controls.enableBilateral) controls.enableBilateral.checked = Boolean(params.enable_bilateral);
    if (controls.bilateralD) controls.bilateralD.value = String(params.bilateral_d);
    if (controls.sigmaColor) controls.sigmaColor.value = String(params.sigma_color);
    if (controls.sigmaSpace) controls.sigmaSpace.value = String(params.sigma_space);
    if (controls.enableClahe) controls.enableClahe.checked = Boolean(params.enable_clahe);
    if (controls.claheClip) controls.claheClip.value = String(params.clahe_clip);
    if (controls.claheGrid) controls.claheGrid.value = String(params.clahe_grid);
    syncLabels(params);
  }

  function syncLabels(params = getState().params) {
    setText("pNoiseValue", Number(params.noise_sigma).toFixed(1));
    setText("pBlurValue", `${params.blur_kernel}×${params.blur_kernel}`);
    setText("pBrightnessValue", formatSigned(params.brightness_shift));
    setText("pRotateValue", `${formatSigned(params.rotate_deg)}°`);
    setText("pBilateralDValue", String(params.bilateral_d));
    setText("pSigmaColorValue", String(params.sigma_color));
    setText("pSigmaSpaceValue", String(params.sigma_space));
    setText("pClaheClipValue", Number(params.clahe_clip).toFixed(1));
    setText("pClaheGridValue", `${params.clahe_grid}×${params.clahe_grid}`);
  }

  function readImageParams() {
    return {
      noise_sigma: Number(controls.noise?.value || 0),
      blur_kernel: Number(controls.blur?.value || 1),
      brightness_shift: Number(controls.brightness?.value || 0),
      rotate_deg: Number(controls.rotate?.value || 0),
      enable_bilateral: Boolean(controls.enableBilateral?.checked),
      bilateral_d: Number(controls.bilateralD?.value || 5),
      sigma_color: Number(controls.sigmaColor?.value || 40),
      sigma_space: Number(controls.sigmaSpace?.value || 40),
      enable_clahe: Boolean(controls.enableClahe?.checked),
      clahe_clip: Number(controls.claheClip?.value || 2),
      clahe_grid: Number(controls.claheGrid?.value || 8),
    };
  }

  function markDirty(nextDirty) {
    if (dirtyHint) dirtyHint.hidden = !nextDirty;
  }

  function updateParamsFromControls() {
    setParams(readImageParams());
    syncLabels(getState().params);
  }

  Object.values(controls).forEach((control) => {
    if (!control) return;
    control.addEventListener("input", () => {
      updateParamsFromControls();
      markDirty(true);
    });
    control.addEventListener("change", () => {
      updateParamsFromControls();
      markDirty(true);
    });
  });

  function renderSource(state) {
    const result = state.lastResult;
    const preview = result?.stages?.[0]?.image_url || state.source.previewUrl || "";
    if (sourceImage) {
      if (preview) {
        sourceImage.src = preview;
        sourceImage.hidden = false;
        if (sourceEmpty) sourceEmpty.hidden = true;
      } else {
        sourceImage.removeAttribute("src");
        sourceImage.hidden = true;
        if (sourceEmpty) sourceEmpty.hidden = false;
      }
    }

    if (sourceLabel) sourceLabel.textContent = state.source.label || "Chưa chọn ảnh";
    if (sourceMeta) {
      const resolution = result?.resolution;
      const bits = [];
      if (resolution) bits.push(`${resolution.width} × ${resolution.height}`);
      if (result) bits.push(modeLabel(result.detector_mode));
      if (result?.applied_degradations?.length) bits.push(`${result.applied_degradations.length} suy giảm S0`);
      sourceMeta.textContent = bits.join(" · ");
    }
  }

  function updateStageMetrics(result) {
    result?.stages?.forEach((stage, index) => {
      const metric = $(`stageMetric${index}`);
      if (metric) metric.textContent = stage.metric_badge || stage.step_code;
    });
  }

  function renderBench(state) {
    const result = state.lastResult;
    const index = Math.max(0, Math.min(4, Number(state.selectedStage) || 0));

    stageTabs.forEach((tab) => {
      tab.setAttribute("aria-selected", String(Number(tab.dataset.stageIndex) === index));
    });

    if (!result?.stages?.length) {
      stageTabs.forEach((tab, index) => {
        const metric = $(`stageMetric${index}`);
        if (metric) metric.textContent = DEFAULT_STAGE_METRICS[index] || "—";
      });
      if (beforeImg && state.source.previewUrl) beforeImg.src = state.source.previewUrl;
      if (afterImg && state.source.previewUrl) afterImg.src = state.source.previewUrl;
      if (sideBefore && state.source.previewUrl) sideBefore.src = state.source.previewUrl;
      if (sideAfter && state.source.previewUrl) sideAfter.src = state.source.previewUrl;
      if (rightBadge) rightBadge.textContent = "Chưa có kết quả";
      if (stageTitle) stageTitle.textContent = "Chưa có kết quả phân tích";
      if (techTitle) techTitle.textContent = "S0–S4 · Chưa có dữ liệu";
      if (techBody) techBody.textContent = "Chạy nhận diện trước để xem chuỗi xử lý ảnh.";
      if (degradationBanner) degradationBanner.hidden = true;
      pipelineOverlay.clear();
      return;
    }

    const s0 = result.stages[0];
    const active = result.stages[index] || result.stages[4];

    if (beforeImg) beforeImg.src = s0.image_url;
    if (afterImg) afterImg.src = active.image_url;
    if (sideBefore) sideBefore.src = s0.image_url;
    if (sideAfter) sideAfter.src = active.image_url;
    if (index === 4) {
      pipelineOverlay.sync(result.detections || [], result.resolution);
    } else {
      pipelineOverlay.clear();
    }

    if (rightBadge) rightBadge.textContent = `${active.step_code} · ${active.name}`;
    if (stageTitle) stageTitle.textContent = `${active.step_code} · ${active.name}`;
    if (techTitle) techTitle.textContent = `${active.step_code} · ${active.name} · ${active.tech_label || ""}`;
    if (techBody) {
      techBody.textContent = `${active.tech_label ? `${active.tech_label}. ` : ""}${active.rationale || ""}`;
    }

    if (result.applied_degradations?.length) {
      if (degradationBanner) degradationBanner.hidden = false;
      if (degradationText) {
        degradationText.textContent = `Đang mô phỏng S0: ${result.applied_degradations.join(" · ")}`;
      }
    } else if (degradationBanner) {
      degradationBanner.hidden = true;
    }
  }

  function renderMetrics(result) {
    const metrics = result?.metrics;
    if (!metrics) {
      ssimToken += 1;
      lastSsimResult = null;
      ssimValueCache = "";
      setText("metricLuminance", "0 → 0");
      setText("metricContrast", "0 → 0");
      setText("metricPsnr", "0 dB");
      setText("metricEntropy", "0 bit");
      if (ssimValue) ssimValue.textContent = "—";
      return;
    }

    setText("metricLuminance", `${metrics.input?.mean_luminance ?? 0} → ${metrics.enhanced?.mean_luminance ?? 0}`);
    setText("metricContrast", `${metrics.input?.rms_contrast ?? 0} → ${metrics.enhanced?.rms_contrast ?? 0}`);
    setText("metricPsnr", `${metrics.psnr_clahe_db ?? 0} dB`);
    setText("metricEntropy", `${metrics.enhanced?.entropy_bits ?? 0} bit`);

    const s0 = result.stages?.[0]?.image_url;
    const s2 = result.stages?.[2]?.image_url;

    if (!s0 || !s2) {
      ssimToken += 1;
      lastSsimResult = null;
      ssimValueCache = "";
      if (ssimValue) ssimValue.textContent = "—";
      return;
    }

    if (result === lastSsimResult && ssimValueCache) {
      if (ssimValue) ssimValue.textContent = ssimValueCache;
      return;
    }

    lastSsimResult = result;
    ssimValueCache = "";
    const token = ++ssimToken;
    if (ssimValue) ssimValue.textContent = "Đang tính…";

    computeSsim(s0, s2)
      .then((value) => {
        if (token !== ssimToken) return;
        const text = value == null ? "—" : value.toFixed(4);
        ssimValueCache = text;
        if (ssimValue) ssimValue.textContent = text;
      })
      .catch(() => {
        if (token !== ssimToken) return;
        ssimValueCache = "—";
        if (ssimValue) ssimValue.textContent = "—";
      });
  }

  function renderStatus(state) {
    if (loading) loading.hidden = !state.running;
    if (updateBtn) updateBtn.disabled = state.running;
    if (updateLabel) updateLabel.textContent = state.running ? "Đang áp dụng…" : "Áp dụng";
    if (resetBtn) resetBtn.disabled = state.running;
    if (state.running) markDirty(false);
  }

  function renderAll(state) {
    setControlValues(state.params);
    renderSource(state);
    updateStageMetrics(state.lastResult);
    renderBench(state);
    renderHistogramSvg(histogram, state.lastResult?.histograms);
    renderMetrics(state.lastResult);
    renderStatus(state);
  }

  updateBtn?.addEventListener("click", () => {
    markDirty(false);
    runCurrent({ reason: "pipeline" });
  });

  resetBtn?.addEventListener("click", () => {
    markDirty(false);
    resetImageParametersAndRun();
  });

  changeImageBtn?.addEventListener("click", () => imageInput?.click());
  imageInput?.addEventListener("change", () => {
    const file = imageInput.files?.[0];
    imageInput.value = "";
    if (file) selectFile(file, { origin: "file" });
  });

  stageTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      setSelectedStage(Number(tab.dataset.stageIndex));
    });
  });

  subscribe(renderAll);
  renderAll(getState());

  return {
    onEnter() {
      renderAll(getState());
    },
  };
}
