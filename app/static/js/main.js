import { showToast } from "./components/toast.js";
import { basename, getState, setHealth, subscribe } from "./core/appState.js";
import { initRouter } from "./core/router.js";
import { initDetectPage } from "./features/detectPage.js";
import { initWebcamPage } from "./features/webcamPage.js";
import { initPipelinePage } from "./features/pipelinePage.js";
import { fetchHealth } from "./lib/apiClient.js";

function initHeaderStatus() {
  const $ = (id) => document.getElementById(id);
  const badge = $("headerModelBadge");
  const dot = $("headerModelDot");
  const nameEl = $("headerModelName");
  const latencyEl = $("headerLatency");

  function render(state) {
    const health = state.health;
    const loaded = Boolean(health.yolo_loaded);
    const path = health.yolo_model_path || "";
    const name = loaded ? basename(path) || "best.pt" : "Chưa nạp .pt";

    if (nameEl) {
      nameEl.textContent = name;
      nameEl.title = path || (loaded ? "best.pt" : "Chưa nạp trọng số YOLO");
    }
    if (dot) {
      dot.dataset.state =
        health.online === false ? "error" : loaded ? "ok" : health.online === null ? "pending" : "idle";
    }
    if (badge) {
      badge.title = loaded
        ? `Đang dùng ${path || "best.pt"} · ${health.yolo_num_classes || 0} lớp trong trọng số`
        : health.online === false
          ? "Không kết nối được tới /api/v1/health"
          : "Chưa nạp trọng số YOLO";
    }
    if (latencyEl) {
      latencyEl.textContent = state.lastLatencyMs > 0 ? `${state.lastLatencyMs.toFixed(1)} ms` : "— ms";
    }
  }

  subscribe(render);
  render(getState());
}

initHeaderStatus();
const pages = { detect: initDetectPage(), pipeline: initPipelinePage(), webcam: initWebcamPage() };
let activePage;
initRouter({
  onChange(route) {
    pages[activePage]?.onLeave?.();
    activePage = route;
    pages[route]?.onEnter?.();
  },
});

fetchHealth().then(health => {
  setHealth({ ...health, online: true });
  if (health.error) showToast(health.error, { type: "error" });
}).catch(error => {
  setHealth({ online: false, error: error.message });
  showToast("Không kết nối được máy chủ.", { type: "error" });
});
