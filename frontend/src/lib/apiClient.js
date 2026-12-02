/**
 * RESTful API v1 Client for Vietnamese Traffic Sign Recognition Backend.
 * Supports both unified server (:5050) and separated frontend (:3000) -> backend (:5050).
 */

const API_BASE =
  window.VN_TSR_API_BASE ||
  (window.location.port === "3000" ? "http://127.0.0.1:5050/api/v1" : "/api/v1");

export async function fetchBootstrap() {
  const resp = await fetch(`${API_BASE}/bootstrap`);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status}: Không tải được dữ liệu khởi tạo hệ thống.`);
  }
  return resp.json();
}

export async function postProcessFile(file, params) {
  const fd = new FormData();
  fd.append("image", file);
  fd.append("params", JSON.stringify(params));
  const resp = await fetch(`${API_BASE}/process`, { method: "POST", body: fd });
  const data = await resp.json();
  if (!resp.ok || data.error) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data;
}

export async function postProcessPayload(payload) {
  const resp = await fetch(`${API_BASE}/process`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok || data.error) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data;
}

export async function postDashcamStep(step, params) {
  const resp = await fetch(`${API_BASE}/dashcam`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ step, params }),
  });
  return resp.json();
}

export async function uploadYoloWeightsFile(file) {
  const fd = new FormData();
  fd.append("model_file", file);
  const resp = await fetch(`${API_BASE}/models`, { method: "POST", body: fd });
  return resp.json();
}

export async function loadNamedYoloModel(modelName) {
  const resp = await fetch(`${API_BASE}/models`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_name: modelName }),
  });
  return resp.json();
}
