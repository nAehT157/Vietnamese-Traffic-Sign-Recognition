/**
 * VN-TSR frontend entrypoint.
 * Three hash-routed pages share one in-memory state: source image, params and
 * the latest /api/v1/process result.
 */

import { showToast } from "./components/toast.js";
import {
  basename,
  getState,
  setBootstrap,
  setHealth,
  setResult,
  setSource,
  subscribe,
} from "./core/appState.js";
import { initRouter } from "./core/router.js";
import { runCurrent } from "./core/runner.js";
import { initCatalogPage } from "./features/catalogPage.js";
import { initDashcamPage } from "./features/dashcamPage.js";
import { initDetectPage } from "./features/detectPage.js";
import { initModelsPage } from "./features/modelsPage.js";
import { initPipelinePage } from "./features/pipelinePage.js";
import { fetchBootstrap, fetchHealth } from "./lib/apiClient.js";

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

function seedFromBootstrap(boot) {
  setBootstrap(boot);
  setHealth({
    online: true,
    yolo_loaded: Boolean(boot.yolo_loaded),
    yolo_model_path: boot.yolo_path || null,
    yolo_num_classes: boot.yolo_num_classes || 0,
    error: "",
  });

  const firstScene = boot.sample_cards?.[0];
  if (firstScene) {
    setSource({
      type: "scene",
      sceneId: firstScene.id,
      file: null,
      label: firstScene.title,
      previewUrl: firstScene.thumb_url || "",
      objectUrl: "",
      origin: "scene",
    });
  }

  if (boot.initial_result) {
    setResult(boot.initial_result);
  }
}

function markBootFailure(message) {
  setHealth({ online: false, error: message });
  document.getElementById("detectStatusChip")?.setAttribute("data-state", "error");
  const detectStatusText = document.getElementById("detectStatusText");
  if (detectStatusText) detectStatusText.textContent = "Mất kết nối API";
  const catalogCount = document.getElementById("catalogCountBadge");
  if (catalogCount) catalogCount.textContent = "—";
  const catalogResultCount = document.getElementById("catalogResultCount");
  if (catalogResultCount) catalogResultCount.textContent = "Không tải được dữ liệu bootstrap.";
  const metricsBadge = document.getElementById("metricsBadge");
  if (metricsBadge) metricsBadge.textContent = "Không tải được bootstrap";
  showToast(`Không kết nối được RESTful API Backend: ${message}`, { type: "error" });
}

async function bootstrapApp() {
  initHeaderStatus();

  const pages = {};
  let activePage = null;
  const router = initRouter({
    onChange(route) {
      if (activePage && activePage !== route) pages[activePage]?.onLeave?.();
      pages[route]?.onEnter?.();
      activePage = route;
    },
  });

  pages.detect = initDetectPage();
  pages.pipeline = initPipelinePage();
  const catalogPage = initCatalogPage();
  const modelsPage = initModelsPage();
  const dashcamPage = initDashcamPage();
  pages.experiment = {
    onEnter() {
      modelsPage.onEnter?.();
      catalogPage.onEnter?.();
      dashcamPage.onEnter?.();
    },
    onLeave() {
      dashcamPage.onLeave?.();
    },
  };
  router.refresh();

  let boot;
  try {
    boot = window.__VN_TSR_BOOTSTRAP__ || (await fetchBootstrap());
  } catch (err) {
    markBootFailure(err.message || "Không tải được bootstrap.");
    return;
  }

  seedFromBootstrap(boot);

  if (!boot.initial_result) {
    await runCurrent({ reason: "bootstrap" });
  }

  try {
    const health = await fetchHealth();
    setHealth({
      online: true,
      yolo_loaded: Boolean(health.yolo_loaded),
      yolo_model_path: health.yolo_model_path,
      yolo_num_classes: health.yolo_num_classes,
      error: "",
    });
  } catch (err) {
    // The bootstrap payload still gives us a usable model snapshot; the next
    // /api/v1/models response or reload will refresh this status.
    setHealth({ online: false, error: err.message || "GET /api/v1/health thất bại." });
  }
}

bootstrapApp();
