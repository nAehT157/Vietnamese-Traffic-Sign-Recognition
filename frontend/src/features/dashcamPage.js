/**
 * Dashcam simulator for the experiment tab.
 * Pure Canvas + JavaScript; every sampled frame is sent to POST /api/v1/process.
 */

import { escapeHtml } from "../components/detectionLedger.js";
import { showToast } from "../components/toast.js";
import { getState, subscribe, update } from "../core/appState.js";
import { postProcessFile, postProcessPayload } from "../lib/apiClient.js";

const VEHICLES = {
  car: {
    label: "Xe hơi",
    hud: "Xe hơi · Dashcam kính lái",
    range: [50, 80],
    shake: 1.2,
    zoom: 0.026,
    hint: "Dashcam kính lái · 50–80 km/h",
  },
  motorcycle: {
    label: "Xe máy",
    hud: "Xe máy · Camera ghi-đông",
    range: [30, 50],
    shake: 2.6,
    zoom: 0.05,
    hint: "Camera ghi-đông/mũ bảo hiểm · 30–50 km/h",
  },
};

const CONDITIONS = {
  clear: {
    label: "Trời nắng chuẩn",
    params: { brightness_shift: 0, blur_kernel: 1, noise_sigma: 0, rotate_deg: 0 },
    hint: "brightness 0 · blur 1 · noise 0 · rotate 0°",
  },
  dusk: {
    label: "Chập tối / Đèn pha",
    params: { brightness_shift: -26, blur_kernel: 1, noise_sigma: 3, rotate_deg: 0 },
    hint: "brightness −26 · blur 1 · noise 3 · rotate 0°",
  },
  rain: {
    label: "Mưa mờ kính",
    params: { brightness_shift: -12, blur_kernel: 3, noise_sigma: 14, rotate_deg: 0 },
    hint: "brightness −12 · blur 3 · noise 14 · rotate 0°",
  },
  bumpy: {
    label: "Đường xóc rung lắc",
    params: { brightness_shift: 0, blur_kernel: 1, noise_sigma: 6, rotate_deg: 2 },
    hint: "brightness 0 · blur 1 · noise 6 · rotate 2°",
  },
};

const MODE_HINTS = {
  auto: "Tự động chạy cảnh mẫu · 1.5–3 giây/khung",
  video: "Video hành trình · lấy mẫu 1,4 FPS",
  webcam: "Webcam thật · lấy mẫu 1,4 FPS",
};

const LOG_COOLDOWN_MS = 9000;
const FPS_INTERVAL_MS = 720;
const CAPTURE_WIDTH = 1280;
const CAPTURE_HEIGHT = 720;

const EMPTY_LOG_HTML = `
  <div class="dashcam-log-empty" id="dashcamLogEmpty">
    <span class="dashcam-log-empty-icon" aria-hidden="true">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
        <circle cx="12" cy="12" r="9"/>
        <path d="M12 7v5l3 2"/>
      </svg>
    </span>
    <strong>Chưa có biển báo nào</strong>
    <span>Nhật ký sẽ cập nhật ngay khi camera phát hiện biển báo mới.</span>
  </div>
`;

function formatClock(date = new Date()) {
  return date.toLocaleTimeString("vi-VN", { hour12: false });
}

function formatTimestamp(date = new Date()) {
  return date.toLocaleTimeString("vi-VN", {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Không đọc được khung hình mô phỏng."));
    image.src = src;
  });
}

export function initDashcamPage() {
  const $ = (id) => document.getElementById(id);

  const page = $("page-experiment");
  const canvas = $("dashcamCanvas");
  const ctx = canvas?.getContext("2d");
  if (!page || !canvas || !ctx) return {};

  const stage = $("dashcamStage");
  const hud = $("dashcamHud");
  const idle = $("dashcamIdle");
  const video = $("dashcamVideo");
  const startBtn = $("dashcamStartBtn");
  const startLabel = $("dashcamStartLabel");
  const stopBtn = $("dashcamStopBtn");
  const statusText = $("dashcamStatusText");
  const statusDot = $("dashcamStatusDot");
  const vehicleChip = $("dashcamVehicleChip");
  const sourceHint = $("dashcamSourceHint");
  const conditionHint = $("dashcamConditionHint");
  const voiceToggle = $("dashcamVoiceToggle");
  const imagesInput = $("dashcamImagesInput");
  const videoInput = $("dashcamVideoInput");
  const chooseImagesBtn = $("dashcamChooseImagesBtn");
  const chooseVideoBtn = $("dashcamChooseVideoBtn");
  const webcamBtn = $("dashcamWebcamBtn");
  const vehicleButtons = [...document.querySelectorAll("[data-vehicle]")];
  const conditionButtons = [...document.querySelectorAll("[data-condition]")];
  const experimentTabs = [...document.querySelectorAll("[data-experiment-tab]")];
  const experimentPanels = [...document.querySelectorAll("[data-experiment-panel]")];
  const logList = $("dashcamLogList");
  const logCount = $("dashcamLogCount");
  const logLatency = $("dashcamLogLatency");
  const logNumbers = $("dashcamLogNumbers");
  const clearLogBtn = $("dashcamClearLogBtn");
  const alertBox = $("dashcamAlert");
  const alertName = $("dashcamAlertName");
  const alertMeta = $("dashcamAlertMeta");
  const alertConf = $("dashcamAlertConf");
  const hudVehicle = $("hudVehicle");
  const hudClock = $("hudClock");
  const hudSpeed = $("hudSpeed");
  const hudGps = $("hudGps");
  const hudEngine = $("hudEngine");

  let vehicle = "car";
  let selectedMode = "auto";
  let conditionKey = "clear";
  let running = false;
  let session = 0;
  let autoTimer = null;
  let frameTimer = null;
  let rafId = 0;
  let alertTimer = null;
  let sceneIndex = 0;
  let userIndex = 0;
  let processedFrames = 0;
  let logCountValue = 0;
  let lastLatency = 0;
  let currentImage = null;
  let currentMeta = null;
  let currentDetections = [];
  let currentResult = null;
  let coordSpaceIsCanvas = false;
  let processingFrame = false;
  let videoFile = null;
  let videoUrl = "";
  let webcamStream = null;
  let userAssets = [];
  let sampleScenes = [];
  let sceneBaseCache = new Map();
  let lastSeen = new Map();
  let voiceEnabled = Boolean(voiceToggle?.checked);

  const captureCanvas = document.createElement("canvas");
  captureCanvas.width = CAPTURE_WIDTH;
  captureCanvas.height = CAPTURE_HEIGHT;
  const captureCtx = captureCanvas.getContext("2d");

  function currentVehicle() {
    return VEHICLES[vehicle] || VEHICLES.car;
  }

  function currentCondition() {
    return CONDITIONS[conditionKey] || CONDITIONS.clear;
  }

  function effectiveParams() {
    return { ...getState().params, ...currentCondition().params };
  }

  function setStatus(text, state = "idle") {
    if (statusText) statusText.textContent = text;
    if (statusDot) statusDot.dataset.state = state;
  }

  function setHudEngine(text) {
    if (hudEngine) hudEngine.textContent = text;
  }

  function updateVehicleUI() {
    const config = currentVehicle();
    vehicleButtons.forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.vehicle === vehicle));
    });
    if (vehicleChip) vehicleChip.textContent = `${config.label} · ${config.range[0]}–${config.range[1]} km/h`;
    if (hudVehicle) hudVehicle.textContent = config.hud;
  }

  function updateModeUI() {
    if (startLabel && !running) startLabel.textContent = "Chạy Auto Drive";
  }

  function updateSourceHint() {
    if (!sourceHint) return;
    if (selectedMode === "video") {
      sourceHint.textContent = videoFile ? `Video: ${videoFile.name}` : "Chưa chọn video hành trình.";
      return;
    }
    if (selectedMode === "webcam") {
      sourceHint.textContent = webcamStream ? "Webcam đang hoạt động." : "Webcam sẽ được yêu cầu khi bắt đầu.";
      return;
    }
    sourceHint.textContent = userAssets.length
      ? `${userAssets.length} ảnh hành trình đã chọn`
      : "Đang dùng 6 cảnh mẫu QCVN";
  }

  function updateConditionUI() {
    const condition = currentCondition();
    conditionButtons.forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.condition === conditionKey));
    });
    if (conditionHint) conditionHint.textContent = condition.hint;
  }

  function updateRunningUI() {
    if (startBtn) startBtn.disabled = running;
    if (startLabel) startLabel.textContent = running ? "Đang mô phỏng…" : "Chạy Auto Drive";
    if (stopBtn) stopBtn.disabled = !running;
    if (idle) idle.hidden = running;
    if (hud) hud.hidden = !running;
    page.classList.toggle("is-simulating", running);
    if (!running) updateModeUI();
  }

  function updateLogFoot() {
    if (logCount) logCount.textContent = `${logCountValue} biển báo`;
    if (logLatency) logLatency.textContent = lastLatency > 0 ? `API ${lastLatency.toFixed(0)} ms` : "API —";
    if (logNumbers) logNumbers.textContent = `${processedFrames} khung · ${logCountValue} biển báo`;
  }

  function drawIdleCanvas() {
    const width = canvas.width;
    const height = canvas.height;
    const sky = ctx.createLinearGradient(0, 0, 0, height);
    sky.addColorStop(0, "#0a2a22");
    sky.addColorStop(0.52, "#0d352b");
    sky.addColorStop(1, "#06130f");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, width, height);

    const glow = ctx.createRadialGradient(width * 0.5, height * 0.44, 20, width * 0.5, height * 0.44, width * 0.62);
    glow.addColorStop(0, "rgba(88, 202, 160, 0.22)");
    glow.addColorStop(0.6, "rgba(38, 118, 94, 0.1)");
    glow.addColorStop(1, "rgba(4, 17, 13, 0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, width, height);

    // Perspective road
    ctx.fillStyle = "#18211e";
    ctx.beginPath();
    ctx.moveTo(width * 0.08, height);
    ctx.lineTo(width * 0.92, height);
    ctx.lineTo(width * 0.62, height * 0.48);
    ctx.lineTo(width * 0.38, height * 0.48);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = "rgba(225, 239, 232, 0.65)";
    ctx.lineWidth = 6;
    ctx.setLineDash([38, 28]);
    ctx.beginPath();
    ctx.moveTo(width * 0.5, height * 0.51);
    ctx.lineTo(width * 0.5, height * 0.98);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = "rgba(225, 239, 232, 0.34)";
    ctx.lineWidth = 4;
    for (const offset of [-0.23, 0.23]) {
      ctx.beginPath();
      ctx.moveTo(width * (0.5 + offset * 0.5), height * 0.54);
      ctx.lineTo(width * (0.5 + offset), height);
      ctx.stroke();
    }

    // Horizon / skyline
    ctx.fillStyle = "rgba(5, 24, 18, 0.72)";
    for (let index = 0; index < 14; index += 1) {
      const buildingWidth = 26 + ((index * 37) % 58);
      const buildingHeight = 24 + ((index * 53) % 100);
      const x = (index * 97) % width;
      ctx.fillRect(x, height * 0.48 - buildingHeight, buildingWidth, buildingHeight);
    }
  }

  function drawCover(source, isVideo, animate) {
    const sourceWidth = isVideo ? video.videoWidth || canvas.width : source.naturalWidth || source.width;
    const sourceHeight = isVideo ? video.videoHeight || canvas.height : source.naturalHeight || source.height;
    if (!sourceWidth || !sourceHeight) return;

    const config = currentVehicle();
    const now = performance.now();
    const zoom = animate ? 1.035 + config.zoom * (0.55 + 0.45 * Math.sin(now / 1450)) : 1.035;
    const scale = Math.max(canvas.width / sourceWidth, canvas.height / sourceHeight) * zoom;
    const drawWidth = sourceWidth * scale;
    const drawHeight = sourceHeight * scale;
    const shakeX = animate ? Math.sin(now / 92) * config.shake * 0.65 + Math.sin(now / 39) * config.shake * 0.35 : 0;
    const shakeY = animate ? Math.cos(now / 117) * config.shake * 0.55 : 0;
    const drawX = (canvas.width - drawWidth) / 2 + shakeX;
    const drawY = (canvas.height - drawHeight) / 2 + shakeY;

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(source, drawX, drawY, drawWidth, drawHeight);

    currentMeta = {
      drawX,
      drawY,
      drawWidth,
      drawHeight,
      coordWidth: isVideo || coordSpaceIsCanvas ? canvas.width : sourceWidth,
      coordHeight: isVideo || coordSpaceIsCanvas ? canvas.height : sourceHeight,
    };
  }

  function drawDetections() {
    if (!currentMeta || !currentDetections.length) return;
    const scaleX = currentMeta.drawWidth / currentMeta.coordWidth;
    const scaleY = currentMeta.drawHeight / currentMeta.coordHeight;
    ctx.save();
    ctx.lineWidth = 3;
    ctx.font = '700 17px "Be Vietnam Pro", "Segoe UI", sans-serif';
    ctx.textBaseline = "bottom";

    currentDetections.forEach((detection) => {
      const box = detection.bbox_px;
      if (!Array.isArray(box) || box.length < 4) return;
      const x1 = currentMeta.drawX + Number(box[0]) * scaleX;
      const y1 = currentMeta.drawY + Number(box[1]) * scaleY;
      const x2 = currentMeta.drawX + Number(box[2]) * scaleX;
      const y2 = currentMeta.drawY + Number(box[3]) * scaleY;
      const color =
        detection.category === "warning"
          ? "#f0a41b"
          : detection.category === "mandatory"
            ? "#2680d9"
            : detection.category === "informatory"
              ? "#1f8a68"
              : "#e5484d";

      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));

      const label = `${detection.code || "?"} · ${Math.round((Number(detection.confidence) || 0) * 100)}%`;
      const textWidth = ctx.measureText(label).width;
      const labelHeight = 25;
      const labelX = Math.max(2, Math.min(x1, canvas.width - textWidth - 12));
      const labelY = Math.max(labelHeight + 2, y1);
      ctx.fillRect(labelX, labelY - labelHeight, textWidth + 12, labelHeight);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, labelX + 6, labelY - 5);
    });

    ctx.restore();
  }

  function drawFrame() {
    if (!running) {
      drawIdleCanvas();
      return;
    }

    const showVideo = (selectedMode === "video" || selectedMode === "webcam") && video?.readyState >= 2;
    if (showVideo) {
      drawCover(video, true, true);
      drawDetections();
      return;
    }

    if (currentImage) {
      drawCover(currentImage, false, true);
      drawDetections();
      return;
    }

    drawIdleCanvas();
  }

  function updateHud() {
    if (!running) return;
    const config = currentVehicle();
    const now = performance.now();
    const wave = 0.55 + 0.45 * Math.sin(now / 1650);
    const speed = Math.round(config.range[0] + (config.range[1] - config.range[0]) * wave);
    if (hudSpeed) hudSpeed.textContent = String(speed);
    if (hudClock) hudClock.textContent = formatClock();
    if (hudGps) {
      const latitude = 21.0278 + Math.sin(now / 8900) * 0.0008;
      const longitude = 105.8342 + Math.cos(now / 11300) * 0.0008;
      hudGps.textContent = `${latitude.toFixed(4)}° N · ${longitude.toFixed(4)}° E`;
    }
  }

  function startRenderLoop(token) {
    cancelAnimationFrame(rafId);
    const frame = () => {
      if (token !== session) return;
      drawFrame();
      updateHud();
      rafId = requestAnimationFrame(frame);
    };
    rafId = requestAnimationFrame(frame);
  }

  function cleanupTimers() {
    if (autoTimer) {
      window.clearTimeout(autoTimer);
      autoTimer = null;
    }
    if (frameTimer) {
      window.clearInterval(frameTimer);
      frameTimer = null;
    }
    if (alertTimer) {
      window.clearTimeout(alertTimer);
      alertTimer = null;
    }
    cancelAnimationFrame(rafId);
    rafId = 0;
  }

  function cleanupMedia() {
    if (webcamStream) {
      webcamStream.getTracks().forEach((track) => track.stop());
      webcamStream = null;
    }
    if (video) {
      try {
        video.pause();
      } catch {
        /* ignore */
      }
      video.srcObject = null;
      if (video.getAttribute("src")) {
        video.removeAttribute("src");
      }
      video.load?.();
    }
    if (videoUrl) {
      URL.revokeObjectURL(videoUrl);
      videoUrl = "";
    }
    if (alertBox) alertBox.hidden = true;
  }

  function stopSimulation({ message = "Sẵn sàng", silent = false } = {}) {
    running = false;
    session += 1;
    cleanupTimers();
    cleanupMedia();
    currentDetections = [];
    currentResult = null;
    currentMeta = null;
    processingFrame = false;
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    updateRunningUI();
    drawIdleCanvas();
    if (!silent) setStatus(message, "idle");
    updateSourceHint();
  }

  function beginSession() {
    stopSimulation({ silent: true });
    session += 1;
    running = true;
    processedFrames = 0;
    lastLatency = 0;
    currentDetections = [];
    currentResult = null;
    currentMeta = null;
    if (alertBox) alertBox.hidden = true;
    updateRunningUI();
    updateSourceHint();
    if (idle) idle.hidden = true;
    if (hud) hud.hidden = false;
    if (hudSpeed) hudSpeed.textContent = "0";
    setHudEngine("Đang kết nối API…");
    startRenderLoop(session);
    return session;
  }

  function addLogEntry(detection, timestamp) {
    if (!logList) return;
    logList.querySelector(".dashcam-log-empty")?.remove();
    const pct = Math.round((Number(detection.confidence) || 0) * 100);
    const category = detection.category_vi || detection.category || "Biển báo";
    const categoryClass = detection.category || "";
    const item = document.createElement("article");
    item.className = "dashcam-log-item";
    item.innerHTML = `
      <img class="dashcam-log-roi" alt="">
      <span class="dashcam-log-main">
        <span class="dashcam-log-title">
          <span class="dashcam-log-time mono">${escapeHtml(formatTimestamp(new Date(timestamp)))}</span>
          <span class="signal-tag ${categoryClass}">${escapeHtml(detection.code || "—")}</span>
          <strong>${escapeHtml(detection.name_vi || "Biển báo")}</strong>
        </span>
        <span class="dashcam-log-meta">${escapeHtml(category)}</span>
      </span>
      <span class="dashcam-log-conf mono">${pct}%</span>
    `;
    const roi = item.querySelector(".dashcam-log-roi");
    const roiUrl = detection.roi_data_url || detection.template_data_url || "";
    if (roi && roiUrl) roi.src = roiUrl;
    else roi?.remove();
    logList.prepend(item);
    while (logList.children.length > 50) logList.lastElementChild.remove();
    logCountValue += 1;
    updateLogFoot();
  }

  function speakAlert(detection) {
    if (!voiceEnabled || !window.speechSynthesis) return;
    const utterance = new SpeechSynthesisUtterance(
      `Cảnh báo biển báo ${detection.name_vi || detection.code || ""}. Mã ${detection.code || ""}.`
    );
    utterance.lang = "vi-VN";
    utterance.rate = 1;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
  }

  function showAlert(detection) {
    if (!alertBox) return;
    const pct = Math.round((Number(detection.confidence) || 0) * 100);
    if (alertName) {
      alertName.textContent = `${detection.code || "—"} · ${detection.name_vi || "Biển báo"}`;
    }
    if (alertMeta) {
      alertMeta.textContent = detection.category_vi || detection.category || "QCVN 41:2019";
    }
    if (alertConf) alertConf.textContent = `${pct}%`;
    alertBox.hidden = false;
    if (alertTimer) window.clearTimeout(alertTimer);
    alertTimer = window.setTimeout(() => {
      if (alertBox) alertBox.hidden = true;
    }, 4800);
    speakAlert(detection);
  }

  function handleFreshDetections(detections) {
    const now = Date.now();
    const fresh = [];
    detections.forEach((detection) => {
      const code = detection.code || "—";
      const previous = lastSeen.get(code) || 0;
      if (now - previous < LOG_COOLDOWN_MS) return;
      lastSeen.set(code, now);
      fresh.push(detection);
    });
    fresh.forEach((detection) => addLogEntry(detection, now));
    if (fresh.length) showAlert(fresh[0]);
    else if (detections.length && hudEngine) setHudEngine(`Đang theo dõi ${detections.length} biển báo`);
  }

  function applyResult(result) {
    currentResult = result;
    currentDetections = Array.isArray(result?.detections) ? result.detections : [];
    processedFrames += 1;
    lastLatency = Number(result?.timing?.total_ms) || 0;
    if (lastLatency > 0) {
      update({ lastLatencyMs: lastLatency, lastResultAt: Date.now() });
    }
    setHudEngine(`${currentDetections.length} biển báo · ${lastLatency.toFixed(0)} ms`);
    handleFreshDetections(currentDetections);
    updateLogFoot();
  }

  async function captureFrameBlob() {
    if (!captureCtx) return null;
    const showVideo = (selectedMode === "video" || selectedMode === "webcam") && video?.readyState >= 2;
    const source = showVideo ? video : currentImage;
    if (!source) return null;
    const sourceWidth = showVideo ? video.videoWidth : source.naturalWidth || source.width;
    const sourceHeight = showVideo ? video.videoHeight : source.naturalHeight || source.height;
    if (!sourceWidth || !sourceHeight) return null;

    const scale = Math.max(CAPTURE_WIDTH / sourceWidth, CAPTURE_HEIGHT / sourceHeight);
    const drawWidth = sourceWidth * scale;
    const drawHeight = sourceHeight * scale;
    const drawX = (CAPTURE_WIDTH - drawWidth) / 2;
    const drawY = (CAPTURE_HEIGHT - drawHeight) / 2;
    captureCtx.clearRect(0, 0, CAPTURE_WIDTH, CAPTURE_HEIGHT);
    captureCtx.drawImage(source, drawX, drawY, drawWidth, drawHeight);

    return new Promise((resolve) => {
      captureCanvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.85);
    });
  }

  async function processCanvasFrame(token) {
    if (!running || token !== session || processingFrame) return null;
    processingFrame = true;
    try {
      const blob = await captureFrameBlob();
      if (!blob) return null;
      const file = new File([blob], `dashcam-${Date.now()}.jpg`, { type: "image/jpeg" });
      const result = await postProcessFile(file, effectiveParams());
      if (token !== session) return null;
      applyResult(result);
      return result;
    } catch (error) {
      if (token === session && running) {
        setStatus("Lỗi nhận diện", "error");
        setHudEngine("Không gửi được khung hình");
        showToast(`Mô phỏng gặp lỗi: ${error.message}`, { type: "error" });
      }
      return null;
    } finally {
      processingFrame = false;
    }
  }

  function startFrameSampling(token) {
    if (frameTimer) window.clearInterval(frameTimer);
    frameTimer = window.setInterval(() => {
      if (!running || token !== session) return;
      processCanvasFrame(token);
    }, FPS_INTERVAL_MS);
  }

  function getScenes() {
    return getState().bootstrap?.sample_cards || sampleScenes || [];
  }

  async function getSceneBaseImage(scene, token) {
    const cacheKey = `${scene.id}:${conditionKey}`;
    const cached = sceneBaseCache.get(cacheKey);
    if (cached) return cached;
    try {
      const preview = await postProcessPayload({ scene_id: scene.id, params: effectiveParams() });
      if (token !== session) return null;
      const sourceUrl = preview?.stages?.[0]?.image_url || scene.thumb_url;
      const image = await loadImage(sourceUrl);
      sceneBaseCache.set(cacheKey, image);
      return image;
    } catch {
      try {
        const fallback = await loadImage(scene.thumb_url);
        sceneBaseCache.set(cacheKey, fallback);
        return fallback;
      } catch {
        return null;
      }
    }
  }

  async function runAutoFrame(token) {
    if (!running || token !== session || selectedMode !== "auto") return;
    try {
      let result = null;
      if (userAssets.length) {
        const asset = userAssets[userIndex % userAssets.length];
        userIndex += 1;
        coordSpaceIsCanvas = true;
        currentImage = asset.image;
        currentDetections = [];
        currentResult = null;
        setHudEngine("Đang nhận diện khung hình…");
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        result = await processCanvasFrame(token);
      } else {
        const scenes = getScenes();
        if (!scenes.length) {
          stopSimulation({ message: "Chưa có cảnh mẫu" });
          showToast("Chưa tải được 6 cảnh mẫu QCVN từ /api/v1/bootstrap.", { type: "error" });
          return;
        }
        const scene = scenes[sceneIndex % scenes.length];
        sceneIndex += 1;
        coordSpaceIsCanvas = true;
        setHudEngine("Đang nhận diện cảnh mẫu…");
        const baseImage = await getSceneBaseImage(scene, token);
        if (token !== session) return;
        currentImage = baseImage;
        currentDetections = [];
        currentResult = null;
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        result = await processCanvasFrame(token);
      }
    } catch (error) {
      if (token === session && running) {
        stopSimulation({ message: "Đã dừng do lỗi" });
        setStatus("Lỗi mô phỏng", "error");
        showToast(`Không chạy được Auto Drive: ${error.message}`, { type: "error" });
      }
      return;
    }

    if (!running || token !== session) return;
    const delay = 1500 + Math.random() * 1500;
    autoTimer = window.setTimeout(() => runAutoFrame(token), delay);
  }

  function startAuto() {
    const token = beginSession();
    selectedMode = "auto";
    sceneIndex = 0;
    userIndex = 0;
    updateModeUI();
    updateSourceHint();
    setStatus("Auto Drive đang chạy", "ok");
    runAutoFrame(token);
  }

  async function startVideoPlayback() {
    if (!videoFile) {
      videoInput?.click();
      return;
    }
    const token = beginSession();
    selectedMode = "video";
    updateModeUI();
    updateSourceHint();
    setStatus("Video đang phát", "ok");
    if (!video) return;
    videoUrl = URL.createObjectURL(videoFile);
    video.src = videoUrl;
    video.loop = true;
    try {
      await video.play();
    } catch (error) {
      stopSimulation({ message: "Không phát được video" });
      setStatus("Không phát được video", "error");
      showToast(`Không phát được video: ${error.message}`, { type: "error" });
      return;
    }
    if (token !== session) return;
    startFrameSampling(token);
  }

  async function startWebcam() {
    if (!navigator.mediaDevices?.getUserMedia) {
      showToast("Trình duyệt không hỗ trợ getUserMedia.", { type: "error" });
      return;
    }
    const token = beginSession();
    selectedMode = "webcam";
    updateModeUI();
    updateSourceHint();
    setStatus("Đang mở webcam…", "pending");
    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });
      if (token !== session || !running) {
        webcamStream.getTracks().forEach((track) => track.stop());
        webcamStream = null;
        return;
      }
      if (!video) return;
      video.srcObject = webcamStream;
      await video.play();
      setStatus("Webcam đang chạy", "ok");
      updateSourceHint();
      startFrameSampling(token);
    } catch (error) {
      stopSimulation({ message: "Không mở được webcam" });
      setStatus("Không mở được webcam", "error");
      showToast(`Không mở được webcam: ${error.message}`, { type: "error" });
    }
  }

  function handleStart() {
    if (running) return;
    startAuto();
  }

  function setSelectedVehicle(nextVehicle) {
    if (!VEHICLES[nextVehicle]) return;
    vehicle = nextVehicle;
    updateVehicleUI();
  }

  function setCondition(nextCondition) {
    if (!CONDITIONS[nextCondition]) return;
    conditionKey = nextCondition;
    sceneBaseCache = new Map();
    updateConditionUI();
    if (running) {
      setHudEngine(`Điều kiện: ${currentCondition().label}`);
    }
  }

  function clearUserAssets() {
    userAssets.forEach((asset) => URL.revokeObjectURL(asset.url));
    userAssets = [];
  }

  function resetLog() {
    logCountValue = 0;
    lastSeen = new Map();
    if (logList) logList.innerHTML = EMPTY_LOG_HTML;
    updateLogFoot();
  }

  vehicleButtons.forEach((button) => {
    button.addEventListener("click", () => setSelectedVehicle(button.dataset.vehicle));
  });

  conditionButtons.forEach((button) => {
    button.addEventListener("click", () => setCondition(button.dataset.condition));
  });

  startBtn?.addEventListener("click", handleStart);
  webcamBtn?.addEventListener("click", () => {
    if (!running) startWebcam();
  });
  stopBtn?.addEventListener("click", () => {
    stopSimulation({ message: "Đã dừng mô phỏng" });
    setStatus("Đã dừng", "idle");
  });

  voiceToggle?.addEventListener("change", () => {
    voiceEnabled = Boolean(voiceToggle.checked);
    if (!voiceEnabled && window.speechSynthesis) window.speechSynthesis.cancel();
  });

  chooseImagesBtn?.addEventListener("click", () => imagesInput?.click());
  chooseVideoBtn?.addEventListener("click", () => videoInput?.click());

  imagesInput?.addEventListener("change", async () => {
    const files = [...(imagesInput.files || [])];
    imagesInput.value = "";
    if (!files.length) return;
    stopSimulation({ silent: true });
    clearUserAssets();
    const assets = [];
    for (const file of files) {
      if (!file.type.startsWith("image/")) continue;
      const url = URL.createObjectURL(file);
      try {
        const image = await loadImage(url);
        assets.push({ file, url, image, name: file.name });
      } catch {
        URL.revokeObjectURL(url);
      }
    }
    userAssets = assets;
    selectedMode = "auto";
    updateModeUI();
    updateSourceHint();
    if (!assets.length) {
      showToast("Không đọc được ảnh hành trình đã chọn.", { type: "error" });
      return;
    }
    showToast(`Đã nạp ${assets.length} ảnh hành trình cho Auto Drive.`, { type: "success" });
    startAuto();
  });

  videoInput?.addEventListener("change", () => {
    const file = videoInput.files?.[0];
    videoInput.value = "";
    if (!file) return;
    videoFile = file;
    selectedMode = "video";
    updateModeUI();
    updateSourceHint();
    stopSimulation({ silent: true });
    startVideoPlayback();
  });

  clearLogBtn?.addEventListener("click", resetLog);

  function setExperimentTab(name) {
    experimentTabs.forEach((button) => {
      const active = button.dataset.experimentTab === name;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-selected", String(active));
    });
    experimentPanels.forEach((panel) => {
      const active = panel.dataset.experimentPanel === name;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });
  }

  experimentTabs.forEach((button) => {
    button.addEventListener("click", () => setExperimentTab(button.dataset.experimentTab));
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden && running) {
      stopSimulation({ message: "Đã tạm dừng khi rời cửa sổ" });
    }
  });

  subscribe((state) => {
    const nextScenes = state.bootstrap?.sample_cards || [];
    if (nextScenes !== sampleScenes) {
      sampleScenes = nextScenes;
      if (!running) drawIdleCanvas();
    }
  });

  sampleScenes = getState().bootstrap?.sample_cards || [];
  updateVehicleUI();
  updateModeUI();
  updateConditionUI();
  updateSourceHint();
  updateLogFoot();
  drawIdleCanvas();

  return {
    onEnter() {
      if (!running) drawIdleCanvas();
    },
    onLeave() {
      if (running) stopSimulation({ message: "Đã dừng khi rời tab" });
    },
  };
}
