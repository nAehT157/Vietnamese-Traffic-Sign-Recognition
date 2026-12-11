/**
 * Small accessible toast helper used for real UI events and API errors.
 */

const TYPE_CLASS = {
  success: "toast--success",
  error: "toast--error",
  info: "toast--info",
};

export function showToast(message, { type = "info", timeout = 3600 } = {}) {
  const region = document.getElementById("toastRegion");
  if (!region || !message) return;

  const node = document.createElement("div");
  node.className = `toast ${TYPE_CLASS[type] || TYPE_CLASS.info}`;
  node.setAttribute("role", type === "error" ? "alert" : "status");
  node.textContent = String(message);
  region.append(node);

  window.setTimeout(() => {
    node.classList.add("is-leaving");
    window.setTimeout(() => node.remove(), 180);
  }, Math.max(1200, timeout));
}
