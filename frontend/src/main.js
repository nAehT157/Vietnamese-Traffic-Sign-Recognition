/**
 * Frontend Application Entrypoint (ES Module).
 * Connects UI components and feature modules to Backend RESTful API v1.
 */

import { initOpticalCurtain } from "./components/opticalCurtain.js";
import { initLiveStream } from "./features/liveStream.js";
import { initModelManager } from "./features/modelManager.js";
import { initPipelineLab } from "./features/pipelineLab.js";
import { renderAnalyticsAndCatalog } from "./features/qcvnCatalog.js";
import { fetchBootstrap } from "./lib/apiClient.js";

async function bootstrapApp() {
  initOpticalCurtain();

  const lab = initPipelineLab();
  const stream = initLiveStream({ getParams: () => lab.readParams() });
  const modelMgr = initModelManager({ onModelUpdated: () => lab.runPipeline() });

  // Top-level navigation tabs
  const navTabs = [...document.querySelectorAll(".nav-tab")];
  const labRouteStrip = document.getElementById("labRouteStrip");
  const viewPanels = {
    lab: document.getElementById("view-lab"),
    camera: document.getElementById("view-camera"),
    analytics: document.getElementById("view-analytics"),
  };

  navTabs.forEach((btn, index) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.view;
      navTabs.forEach((tab) => {
        tab.setAttribute("aria-selected", String(tab === btn));
        tab.tabIndex = tab === btn ? 0 : -1;
      });
      Object.entries(viewPanels).forEach(([key, panel]) => {
        panel.hidden = key !== target;
      });
      labRouteStrip.hidden = target !== "lab";
      if (target !== "camera") {
        stream.stopStream();
      }
    });

    btn.addEventListener("keydown", (event) => {
      const nextIndex = {
        ArrowLeft: (index + navTabs.length - 1) % navTabs.length,
        ArrowRight: (index + 1) % navTabs.length,
        Home: 0,
        End: navTabs.length - 1,
      }[event.key];
      if (typeof nextIndex !== "number") return;
      event.preventDefault();
      navTabs[nextIndex].focus();
      navTabs[nextIndex].click();
    });
  });

  try {
    const boot = window.__VN_TSR_BOOTSTRAP__ || (await fetchBootstrap());
    lab.renderSpecimens(boot.sample_cards || []);
    modelMgr.syncInitialStatus(boot.yolo_loaded, boot.yolo_path);
    renderAnalyticsAndCatalog(boot);

    if (boot.initial_result) {
      lab.applyPipelineResult(boot.initial_result);
      if (boot.initial_result.stages && boot.initial_result.stages[4]) {
        stream.setPreviewImage(boot.initial_result.stages[4].image_url);
      }
    } else {
      await lab.runPipeline();
    }
  } catch (err) {
    document.getElementById("stageRationaleText").textContent =
      `Không kết nối được tới RESTful API Backend: ${err.message}`;
  }
}

bootstrapApp();
