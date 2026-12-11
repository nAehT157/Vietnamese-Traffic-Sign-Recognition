/**
 * Single-frame camera capture for the detect page.
 * Primary path: getUserMedia. Fallback: <input capture="environment">.
 */

export function initCameraCapture({ onCapture } = {}) {
  const dialog = document.getElementById("cameraDialog");
  const openBtn = document.getElementById("detectCameraBtn");
  const video = document.getElementById("cameraVideo");
  const stage = document.getElementById("cameraStage");
  const placeholder = document.getElementById("cameraPlaceholder");
  const errorEl = document.getElementById("cameraError");
  const captureBtn = document.getElementById("captureCameraBtn");
  const closeBtn = document.getElementById("closeCameraBtn");
  const useDeviceBtn = document.getElementById("useDeviceCameraBtn");
  const fallbackInput = document.getElementById("cameraFallbackInput");

  if (!dialog || !openBtn || !video || !captureBtn || !fallbackInput) return null;

  let stream = null;
  let lastFocused = null;
  let capturing = false;

  function setError(message = "") {
    if (!errorEl) return;
    errorEl.textContent = message;
    errorEl.hidden = !message;
  }

  function setPlaceholder(message = "") {
    if (!placeholder) return;
    placeholder.textContent = message;
    placeholder.hidden = !message;
  }

  function stopStream() {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
    }
    try {
      video.pause();
    } catch (_) {
      /* ignore */
    }
    video.srcObject = null;
  }

  function closeDialog() {
    stopStream();
    setError("");
    if (dialog.open) dialog.close();
    lastFocused?.focus?.();
  }

  async function openDialog() {
    lastFocused = document.activeElement;
    setError("");
    setPlaceholder("Đang mở camera…");

    if (!navigator.mediaDevices?.getUserMedia) {
      fallbackInput.click();
      return;
    }

    if (!dialog.open) dialog.showModal();

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
      });

      if (!dialog.open) {
        stopStream();
        return;
      }

      video.srcObject = stream;
      await video.play();
      setPlaceholder("");
      stage?.classList.add("is-live");
    } catch (err) {
      const message =
        err?.name === "NotAllowedError"
          ? "Quyền truy cập camera bị từ chối. Hãy cấp quyền hoặc dùng camera thiết bị."
          : "Không mở được webcam. Kiểm tra thiết bị hoặc dùng camera thiết bị.";
      setError(message);
      setPlaceholder("Camera chưa sẵn sàng");
    }
  }

  function captureFrame() {
    if (capturing) return;
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height) {
      setError("Chưa có khung hình từ camera. Vui lòng chờ camera sẵn sàng.");
      return;
    }

    capturing = true;
    captureBtn.disabled = true;

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: false });
    if (!ctx) {
      capturing = false;
      captureBtn.disabled = false;
      setError("Trình duyệt không hỗ trợ đọc khung hình camera.");
      return;
    }

    ctx.drawImage(video, 0, 0, width, height);
    canvas.toBlob(
      (blob) => {
        capturing = false;
        captureBtn.disabled = false;
        if (!blob) {
          setError("Không thể tạo ảnh từ khung hình camera.");
          return;
        }
        const stamp = new Date().toISOString().replace(/[:.]/g, "-");
        const file = new File([blob], `camera-${stamp}.jpg`, { type: "image/jpeg" });
        onCapture?.(file);
        closeDialog();
      },
      "image/jpeg",
      0.92
    );
  }

  openBtn.addEventListener("click", openDialog);
  captureBtn.addEventListener("click", captureFrame);
  closeBtn?.addEventListener("click", closeDialog);
  useDeviceBtn?.addEventListener("click", () => fallbackInput.click());

  dialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    closeDialog();
  });

  dialog.addEventListener("close", () => {
    stopStream();
    stage?.classList.remove("is-live");
    lastFocused?.focus?.();
  });

  video.addEventListener("playing", () => {
    stage?.classList.add("is-live");
    setPlaceholder("");
  });

  fallbackInput.addEventListener("change", () => {
    const file = fallbackInput.files?.[0];
    fallbackInput.value = "";
    if (!file) return;
    closeDialog();
    onCapture?.(file);
  });

  return { open: openDialog, close: closeDialog };
}
