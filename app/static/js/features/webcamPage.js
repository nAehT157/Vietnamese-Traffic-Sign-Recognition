import { getState, subscribe } from "../core/appState.js";
import { postWebcamFrame } from "../lib/apiClient.js";

const $ = id => document.getElementById(id);
const release = stream => stream?.getTracks().forEach(track => track.stop());

function drawResult(canvas, frame, detections) {
  if (canvas.width !== frame.width || canvas.height !== frame.height) {
    canvas.width = frame.width;
    canvas.height = frame.height;
  }
  const ctx = canvas.getContext("2d");
  ctx.drawImage(frame, 0, 0);
  const size = Math.max(16, Math.round(canvas.width / 65));
  ctx.font = `bold ${size}px sans-serif`;
  ctx.lineWidth = Math.max(2, size / 7);
  ctx.strokeStyle = "#36ed9e";
  const list = document.createDocumentFragment();
  for (const det of detections) {
    const [x, y, x2, y2] = det.bbox_px;
    const score = (det.confidence * 100).toFixed(1) + "%";
    const title = det.code + " · " + score;
    const width = ctx.measureText(title).width + 12;
    const left = Math.max(0, Math.min(canvas.width - width, x));
    const top = Math.max(0, y - size - 9);
    ctx.strokeRect(x, y, x2 - x, y2 - y);
    ctx.fillStyle = "#36ed9e";
    ctx.fillRect(left, top, width, size + 9);
    ctx.fillStyle = "#08271c";
    ctx.fillText(title, left + 6, top + size + 1);
    const row = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = det.name_vi;
    const meta = document.createElement("span");
    meta.textContent = title;
    row.append(name, meta);
    list.append(row);
  }
  $("webcamCount").textContent = detections.length;
  $("webcamList").replaceChildren(detections.length ? list : "Chưa phát hiện biển báo.");
}

export function initWebcamPage() {
  const video = $("webcamVideo");
  const canvas = $("webcamCanvas");
  const toggle = $("webcamToggle");
  const conf = $("webcamConf");
  const iou = $("webcamIou");
  let session = null;

  for (const input of [conf, iou]) {
    input.oninput = () => $(input.id + "Value").value = Number(input.value).toFixed(2);
    input.oninput();
  }

  function syncHealth() {
    const { health } = getState();
    toggle.disabled = !session && !health.yolo_loaded;
    if (!session && health.error) $("webcamMessage").textContent = health.error;
  }

  function stop(message = "Bật webcam để bắt đầu") {
    session?.abort();
    session = null;
    release(video.srcObject);
    video.srcObject = null;
    canvas.hidden = true;
    canvas.width = 0;
    $("webcamEmpty").hidden = false;
    $("webcamMessage").textContent = message;
    $("webcamState").textContent = "Đã tắt";
    toggle.textContent = "Bật webcam";
    $("webcamList").textContent = "Chưa có kết quả.";
    $("webcamCount").textContent = "0";
    $("webcamResolution").textContent = "— px";
    $("webcamTime").textContent = "Suy luận — ms";
    $("webcamFPS").textContent = "— FPS";
    syncHealth();
  }

  async function start() {
    if (!navigator.mediaDevices?.getUserMedia) {
      stop("Hãy mở bằng localhost, 127.0.0.1 hoặc HTTPS để dùng camera.");
      return;
    }
    const controller = new AbortController();
    session = controller;
    const { signal } = controller;
    toggle.textContent = "Tắt webcam";
    $("webcamState").textContent = "Đang mở";
    $("webcamMessage").textContent = "Cho phép trình duyệt sử dụng camera.";
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: { ideal: "environment" } },
      });
      if (signal.aborted) return release(stream);
      video.srcObject = stream;
      stream.getVideoTracks()[0].addEventListener("ended", () => stop("Camera đã ngắt kết nối."), { signal });
      await video.play();
      if (signal.aborted) return;
      $("webcamMessage").textContent = "Đang nhận diện khung hình đầu tiên…";
      const frame = document.createElement("canvas");
      const ctx = frame.getContext("2d");
      let since = performance.now();
      let count = 0;
      // Process one frame at a time so slower inference cannot build a queue.
      while (!signal.aborted) {
        if (video.readyState < 2) {
          await new Promise(resolve => requestAnimationFrame(resolve));
          continue;
        }
        const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
        const width = Math.round(video.videoWidth * scale);
        const height = Math.round(video.videoHeight * scale);
        if (frame.width !== width || frame.height !== height) {
          frame.width = width;
          frame.height = height;
        }
        ctx.drawImage(video, 0, 0, width, height);
        const blob = await new Promise(resolve => frame.toBlob(resolve, "image/jpeg", 0.9));
        if (signal.aborted) return;
        if (!blob) throw new Error("Không đọc được khung hình.");
        const result = await postWebcamFrame(blob, {
          yolo_conf: Number(conf.value), yolo_iou: Number(iou.value),
        }, signal);
        if (signal.aborted) return;
        drawResult(canvas, frame, result.detections);
        canvas.hidden = false;
        $("webcamEmpty").hidden = true;
        $("webcamState").textContent = "Đang nhận diện";
        $("webcamResolution").textContent = width + " × " + height + " px";
        $("webcamTime").textContent = "Suy luận " + result.inference_ms.toFixed(1) + " ms";
        count++;
        const now = performance.now();
        if (now - since >= 1000) {
          $("webcamFPS").textContent = (1000 * count / (now - since)).toFixed(1) + " FPS";
          since = now;
          count = 0;
        }
        await new Promise(resolve => requestAnimationFrame(resolve));
      }
    } catch (error) {
      if (signal.aborted) return;
      const reasons = {
        NotAllowedError: "Camera bị chặn. Hãy cấp quyền trong trình duyệt rồi thử lại.",
        NotFoundError: "Không tìm thấy camera trên thiết bị.",
        NotReadableError: "Không mở được camera. Kiểm tra ứng dụng khác đang dùng camera.",
        TypeError: "Mất kết nối với máy chủ. Hãy thử lại.",
      };
      stop(reasons[error.name] || error.message || "Không thể nhận diện từ webcam.");
    }
  }

  toggle.onclick = () => session ? stop() : start();
  window.addEventListener("pagehide", () => stop());
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && session) stop();
  });
  subscribe(syncHealth);
  syncHealth();
  return { onLeave: () => stop() };
}
