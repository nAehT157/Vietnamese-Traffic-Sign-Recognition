/**
 * RESTful API v1 client for the VN-TSR static-image backend.
 * Unified server (:5050) and separated static frontend (:3000) are supported.
 */

const API_BASE =
  window.VN_TSR_API_BASE ||
  (window.location.port === "3000" ? "http://127.0.0.1:5050/api/v1" : "/api/v1");

async function readJson(resp) {
  const contentType = resp.headers.get("content-type") || "";
  if (!contentType.includes("application/json")) {
    throw new Error(`HTTP ${resp.status}: phản hồi không phải JSON.`);
  }
  return resp.json();
}

export async function fetchHealth() {
  const resp = await fetch(`${API_BASE}/health`, {
    headers: { Accept: "application/json" },
    cache: "no-store",
  });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}: không đọc được trạng thái dịch vụ.`);
  return readJson(resp);
}

export async function fetchBootstrap() {
  const resp = await fetch(`${API_BASE}/bootstrap`, {
    headers: { Accept: "application/json" },
  });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}: không tải được dữ liệu khởi tạo hệ thống.`);
  return readJson(resp);
}

export async function postProcessFile(file, params) {
  const fd = new FormData();
  fd.append("image", file);
  fd.append("params", JSON.stringify(params));
  const resp = await fetch(`${API_BASE}/process`, { method: "POST", body: fd });
  const data = await readJson(resp);
  if (!resp.ok || data.error) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data;
}

export async function postProcessPayload(payload) {
  const resp = await fetch(`${API_BASE}/process`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await readJson(resp);
  if (!resp.ok || data.error) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data;
}

export async function uploadYoloWeightsFile(file) {
  const fd = new FormData();
  fd.append("model_file", file);
  const resp = await fetch(`${API_BASE}/models`, { method: "POST", body: fd });
  return readJson(resp);
}

export async function loadNamedYoloModel(modelName) {
  const resp = await fetch(`${API_BASE}/models`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({ model_name: modelName }),
  });
  return readJson(resp);
}
