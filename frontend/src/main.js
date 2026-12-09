/**
 * Frontend Application Entrypoint (ES Module — Static Image Traffic Sign Recognition).
 * Connects UI components and feature modules to Backend RESTful API v1.
 */

import { initOpticalCurtain } from "./components/opticalCurtain.js";
import { initModelManager } from "./features/modelManager.js";
import { initPipelineLab } from "./features/pipelineLab.js";
import { renderAnalyticsAndCatalog } from "./features/qcvnCatalog.js";
import { fetchBootstrap } from "./lib/apiClient.js";

async function bootstrapApp() {
  initOpticalCurtain();

  const lab = initPipelineLab();
  const modelMgr = initModelManager({
    onModelUpdated: (yoloLoaded) => {
      lab.setYoloAvailable(Boolean(yoloLoaded));
      lab.runPipeline();
    },
  });

  // Top-level navigation tabs (Static Image Lab & Analytics/QCVN)
  const navTabs = [...document.querySelectorAll(".nav-tab")];
  const labRouteStrip = document.getElementById("labRouteStrip");
  const viewPanels = {
    lab: document.getElementById("view-lab"),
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
        if (panel) panel.hidden = key !== target;
      });
      if (labRouteStrip) labRouteStrip.hidden = target !== "lab";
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
    lab.setYoloAvailable(Boolean(boot.yolo_loaded));
    lab.renderSpecimens(boot.sample_cards || []);
    modelMgr.syncInitialStatus(boot.yolo_loaded, boot.yolo_path, boot.yolo_num_classes);
    renderAnalyticsAndCatalog(boot);

    if (boot.initial_result) {
      lab.applyPipelineResult(boot.initial_result);
    } else {
      await lab.runPipeline();
    }
  } catch (err) {
    const rationale = document.getElementById("stageRationaleText");
    if (rationale) {
      rationale.textContent = `Không kết nối được tới RESTful API Backend: ${err.message}`;
    }
  }
}

bootstrapApp();
