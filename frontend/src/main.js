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
  const navTabs = document.querySelectorAll(".nav-tab");
  const viewPanels = {
    lab: document.getElementById("view-lab"),
    camera: document.getElementById("view-camera"),
    analytics: document.getElementById("view-analytics"),
  };

  navTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.view;
      navTabs.forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
      Object.entries(viewPanels).forEach(([key, panel]) => {
        panel.hidden = key !== target;
      });
      if (target !== "camera") {
        stream.stopStream();
      }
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
