/**
 * Live Video (.mp4), Browser Webcam & Simulated Dashcam Stream Feature Module.
 */

import { renderDetections } from "../components/detectionLedger.js";
import { postDashcamStep, postProcessPayload } from "../lib/apiClient.js";

export function initLiveStream({ getParams }) {
  const chooseVideoBtn = document.getElementById("chooseVideoBtn");
  const videoFileInput = document.getElementById("videoFileInput");
  const startDashcamBtn = document.getElementById("startDashcamBtn");
  const startWebcamBtn = document.getElementById("startWebcamBtn");
  const stopStreamBtn = document.getElementById("stopStreamBtn");
  const streamSourceVideo = document.getElementById("streamSourceVideo");
  const streamOutputImg = document.getElementById("streamOutputImg");
  const streamModeBadge = document.getElementById("streamModeBadge");
  const dashcamRouteNote = document.getElementById("dashcamRouteNote");
  const dashcamTelemetry = document.getElementById("dashcamTelemetry");
  const streamLogList = document.getElementById("streamLogList");
  const clearStreamLogBtn = document.getElementById("clearStreamLogBtn");

  const captureCanvas = document.createElement("canvas");
  let streamType = null;
  let streamActive = false;
  let dashcamStep = 0;
  let webcamStream = null;
  let videoObjectUrl = null;

  function stopStream() {
    streamActive = false;
    streamType = null;
    stopStreamBtn.disabled = true;

    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
    streamSourceVideo.pause();
    streamSourceVideo.removeAttribute("src");
    streamSourceVideo.srcObject = null;
    if (videoObjectUrl) {
      URL.revokeObjectURL(videoObjectUrl);
      videoObjectUrl = null;
    }
    streamModeBadge.textContent = "Trạng thái: Đã dừng luồng xử lý";
  }

  stopStreamBtn.addEventListener("click", stopStream);
  clearStreamLogBtn.addEventListener("click", () => {
    streamLogList.innerHTML = `<div class="empty-ledger"><p>Đã xóa nhật ký phát hiện.</p></div>`;
  });

  startDashcamBtn.addEventListener("click", () => {
    stopStream();
    streamActive = true;
    streamType = "dashcam";
    stopStreamBtn.disabled = false;
    streamModeBadge.textContent = "Đang chạy: Camera Hành trình Giả lập";
    streamLogList.innerHTML = "";
    loopDashcam();
  });

  async function loopDashcam() {
    while (streamActive && streamType === "dashcam") {
      try {
        const data = await postDashcamStep(dashcamStep++, getParams());
        if (!streamActive || streamType !== "dashcam") break;
        streamOutputImg.src = data.stages[4].image_url;
        dashcamRouteNote.textContent = `${data.dashcam.route_note} (Vận tốc xe: ${data.dashcam.speed_kmh} km/h)`;
        dashcamTelemetry.textContent = `${data.timing.total_ms.toFixed(1)} ms · ${data.timing.fps.toFixed(1)} FPS`;
        if (data.detections && data.detections.length > 0) {
          renderDetections(data.detections.slice(0, 1), streamLogList, false);
          while (streamLogList.children.length > 8) {
            streamLogList.removeChild(streamLogList.lastElementChild);
          }
        }
      } catch {
        break;
      }
      await new Promise((r) => setTimeout(r, 380));
    }
  }

  chooseVideoBtn.addEventListener("click", () => videoFileInput.click());

  videoFileInput.addEventListener("change", () => {
    if (!videoFileInput.files || !videoFileInput.files[0]) return;
    const file = videoFileInput.files[0];
    stopStream();
    videoObjectUrl = URL.createObjectURL(file);
    streamSourceVideo.src = videoObjectUrl;
    streamSourceVideo.loop = true;
    streamActive = true;
    streamType = "video";
    stopStreamBtn.disabled = false;
    streamModeBadge.textContent = `Video: ${file.name}`;
    dashcamRouteNote.textContent = `Đang đọc và nhận diện từng khung hình từ tệp video: ${file.name}`;
    streamLogList.innerHTML = "";

    streamSourceVideo.onloadeddata = () => {
      streamSourceVideo.play().then(() => loopVideoOrWebcam("video")).catch(() => {});
    };
  });

  startWebcamBtn.addEventListener("click", async () => {
    stopStream();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      dashcamRouteNote.textContent = "Trình duyệt hiện tại không hỗ trợ truy cập Webcam.";
      return;
    }
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 } },
        audio: false,
      });
      webcamStream = media;
      streamSourceVideo.srcObject = media;
      await streamSourceVideo.play();
      streamActive = true;
      streamType = "webcam";
      stopStreamBtn.disabled = false;
      streamModeBadge.textContent = "Webcam Trực tiếp";
      dashcamRouteNote.textContent = "Đưa ảnh hoặc biển báo giao thông ra trước ống kính camera để nhận diện.";
      streamLogList.innerHTML = "";
      loopVideoOrWebcam("webcam");
    } catch (err) {
      dashcamRouteNote.textContent = `Không mở được Webcam: ${err.message}`;
    }
  });

  async function loopVideoOrWebcam(expectedType) {
    const ctx = captureCanvas.getContext("2d");
    while (streamActive && streamType === expectedType) {
      const vw = streamSourceVideo.videoWidth;
      const vh = streamSourceVideo.videoHeight;
      if (vw > 0 && vh > 0 && !streamSourceVideo.paused && !streamSourceVideo.ended) {
        const targetW = Math.min(800, vw);
        const targetH = Math.round((vh / vw) * targetW);
        captureCanvas.width = targetW;
        captureCanvas.height = targetH;
        ctx.drawImage(streamSourceVideo, 0, 0, targetW, targetH);
        const frameDataUrl = captureCanvas.toDataURL("image/jpeg", 0.84);

        try {
          const data = await postProcessPayload({ image_base64: frameDataUrl, params: getParams() });
          if (!streamActive || streamType !== expectedType) break;
          if (data.stages && data.stages[4]) {
            streamOutputImg.src = data.stages[4].image_url;
            dashcamTelemetry.textContent = `${data.timing.total_ms.toFixed(1)} ms · ${data.timing.fps.toFixed(1)} FPS`;
            if (data.detections && data.detections.length > 0) {
              renderDetections(data.detections.slice(0, 1), streamLogList, false);
              while (streamLogList.children.length > 8) {
                streamLogList.removeChild(streamLogList.lastElementChild);
              }
            }
          }
        } catch {
          break;
        }
      }
      await new Promise((r) => setTimeout(r, 180));
    }
  }

  return {
    stopStream,
    setPreviewImage(url) {
      if (!streamActive && url) streamOutputImg.src = url;
    },
  };
}
