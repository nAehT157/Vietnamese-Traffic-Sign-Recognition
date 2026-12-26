/**
 * Mô phỏng Camera & Thực nghiệm · model management + training metrics (#experiment)
 * Model management via POST /api/v1/models and metrics from GET /api/v1/bootstrap.
 */

import { escapeHtml } from "../components/detectionLedger.js";
import { showToast } from "../components/toast.js";
import {
  basename,
  getState,
  setHealth,
  setParams,
  subscribe,
} from "../core/appState.js";
import { runCurrent } from "../core/runner.js";
import { loadNamedYoloModel, uploadYoloWeightsFile } from "../lib/apiClient.js";

function formatNumber(value, digits = 4) {
  if (value === null || value === undefined || value === "") return "—";
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric.toFixed(digits) : "—";
}

function formatPercent(value) {
  if (value === null || value === undefined || value === "") return "—";
  const numeric = Number(value);
  return Number.isFinite(numeric) ? `${(numeric * 100).toFixed(2)}%` : "—";
}

function computeF1(precision, recall) {
  const p = Number(precision);
  const r = Number(recall);
  if (!Number.isFinite(p) || !Number.isFinite(r) || p + r === 0) return null;
  return (2 * p * r) / (p + r);
}

function escapeAttribute(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => {
    const map = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    };
    return map[character];
  });
}

export function initModelsPage() {
  const $ = (id) => document.getElementById(id);

  const metricsBadge = $("metricsBadge");
  const modelStatusChip = $("modelStatusChip");
  const activeModelPath = $("activeModelPath");
  const activeModelClasses = $("activeModelClasses");
  const modelStatusText = $("modelStatusText");
  const modelList = $("modelList");
  const modelUploadBtn = $("modelUploadBtn");
  const modelReloadBestBtn = $("modelReloadBestBtn");
  const modelFileInput = $("modelFileInput");
  const modelImgsz = $("modelImgsz");
  const modelAgnosticNms = $("modelAgnosticNms");
  const inferenceModelName = $("inferenceModelName");
  const inferenceModelMeta = $("inferenceModelMeta");
  const inferenceSavedHint = $("inferenceSavedHint");

  const metricsTableBody = $("metricsTableBody");
  const metricsSourceNote = $("metricsSourceNote");

  let lastBootstrap = null;
  let availableModels = [];
  let statusPinned = false;
  let busy = false;
  let savedHintTimer = null;

  function applyStatus(message, tone = "") {
    if (!modelStatusText) return;
    modelStatusText.textContent = message || "";
    modelStatusText.classList.toggle("is-ok", tone === "ok");
    modelStatusText.classList.toggle("is-error", tone === "error");
  }

  function setStatus(message, tone = "") {
    statusPinned = true;
    applyStatus(message, tone);
  }

  function setBusy(nextBusy) {
    busy = Boolean(nextBusy);
    if (modelUploadBtn) modelUploadBtn.disabled = busy;
    if (modelReloadBestBtn) modelReloadBestBtn.disabled = busy;
    if (modelFileInput) modelFileInput.disabled = busy;
    modelList?.querySelectorAll(".model-item").forEach((button) => {
      button.disabled = busy;
    });
    if (modelStatusChip) {
      modelStatusChip.textContent = busy
        ? "Đang nạp…"
        : getState().health.yolo_loaded
          ? "Đã nạp"
          : "Chưa nạp";
      modelStatusChip.classList.toggle("chip-strong", Boolean(getState().health.yolo_loaded));
    }
  }

  function renderModelList() {
    if (!modelList) return;
    if (!availableModels.length) {
      modelList.innerHTML = `<div class="empty-inline">Chưa tìm thấy tệp <span class="mono">.pt</span> trong <span class="mono">backend/models/</span>. Hãy nạp trọng số mới.</div>`;
      return;
    }

    const active = basename(getState().health.yolo_model_path);
    modelList.innerHTML = availableModels
      .map((name) => {
        const isActive = name === active;
        return `
          <button type="button" class="model-item${isActive ? " is-active" : ""}" data-model-name="${escapeAttribute(name)}" ${busy ? "disabled" : ""} title="Nạp trọng số ${escapeAttribute(name)}">
            <span class="model-item-tag" aria-hidden="true">.pt</span>
            <span class="model-item-copy">
              <strong>${escapeHtml(name)}</strong>
              <span>${isActive ? "Đang hoạt động trên backend" : "Sẵn sàng nạp vào bộ nhớ"}</span>
            </span>
            <span class="model-item-state">${isActive ? "Đang dùng" : "Nạp →"}</span>
          </button>
        `;
      })
      .join("");
  }

  function updateLatencyMetric(state) {
    const latency = document.getElementById("metricsLatency");
    if (latency) {
      latency.textContent = state.lastLatencyMs > 0 ? `${state.lastLatencyMs.toFixed(1)} ms` : "—";
    }
  }

  function renderModelState(state) {
    const loaded = Boolean(state.health.yolo_loaded);
    const path = state.health.yolo_model_path || "";
    const name = loaded ? basename(path) || "best.pt" : "Chưa nạp .pt";

    if (activeModelPath) activeModelPath.textContent = loaded ? path || name : "Chưa nạp trọng số YOLO";
    if (activeModelClasses) {
      activeModelClasses.textContent = loaded
        ? `${state.health.yolo_num_classes || 0} lớp trong trọng số · Ultralytics YOLO`
        : "Đang dùng OpenCV Baseline · HSV + mẫu QCVN";
    }

    if (modelStatusChip) {
      modelStatusChip.textContent = busy
        ? "Đang nạp…"
        : loaded
          ? "Đã nạp"
          : "Chưa nạp";
      modelStatusChip.classList.toggle("chip-strong", loaded);
    }

    if (inferenceModelName) inferenceModelName.textContent = name;
    if (inferenceModelMeta) {
      inferenceModelMeta.textContent = loaded
        ? `${state.health.yolo_num_classes || 0} lớp · nguồn /api/v1/health`
        : "Chưa có trọng số YOLO · /api/v1/health";
    }

    if (!statusPinned) {
      if (state.health.online === false) {
        applyStatus("Không kết nối được tới /api/v1/health.", "error");
      } else if (state.health.online === null) {
        applyStatus("Đang kiểm tra trạng thái mô hình…");
      } else if (loaded) {
        applyStatus(`Đã nạp trọng số YOLO: ${path || name} (${state.health.yolo_num_classes || 0} lớp trong trọng số).`, "ok");
      } else {
        applyStatus("Chưa có best.pt trong backend/models/: sẵn sàng nạp tệp .pt trực tiếp.");
      }
    }

    renderModelList();
    updateLatencyMetric(state);
  }

  function renderMetrics(boot) {
    const tm = boot?.trained_metrics;
    const status = boot?.trained_metrics_status || {};
    const ev = tm?.evaluation;

    if (!tm || !ev) {
      const state = status.state || "missing";
      const label =
        state === "mismatch"
          ? "Metrics không khớp checkpoint"
          : state === "legacy"
            ? "Metrics cũ không dùng"
            : "Chưa có metrics hợp lệ";
      if (metricsBadge) metricsBadge.textContent = label;
      if (metricsTableBody) {
        metricsTableBody.innerHTML = `<tr><td colspan="3" class="table-empty">${escapeHtml(
          status.message || "Không có metrics.json khớp SHA256 checkpoint đang nạp."
        )}</td></tr>`;
      }
      if (metricsSourceNote) {
        metricsSourceNote.textContent = `Nguồn: GET /api/v1/bootstrap → trained_metrics_status (${state}). Không hiển thị số liệu không khớp checkpoint.`;
      }
      return;
    }

    const model = tm.model || {};
    const hash = String(model.sha256 || "").slice(0, 8);
    const f1 = computeF1(ev.precision, ev.recall);
    if (metricsBadge) {
      metricsBadge.textContent = `metrics.json · ${model.name || "YOLO"} · ${hash || "no-hash"}`;
    }

    const rows = [
      ["mAP@0.5", ev.map50, "Mean Average Precision · IoU 0.5"],
      ["mAP@0.5:0.95", ev.map50_95, "Mean Average Precision · IoU 0.5 → 0.95"],
      ["Precision", ev.precision, "Độ chính xác của các dự đoán dương"],
      ["Recall", ev.recall, "Tỷ lệ biển báo thực tế được tìm thấy"],
      ["F1-score", f1, "F1 = 2·P·R / (P + R), suy ra từ Precision và Recall"],
    ];

    const upload = ev.upload_threshold || {};
    const infoRows = [
      [
        "Tập đánh giá",
        `${formatNumber(ev.images, 0)} ảnh · ${formatNumber(ev.gt_boxes, 0)} GT box`,
        `${ev.dataset || "—"} · ${formatNumber(ev.classes_with_gt, 0)}/${formatNumber(ev.total_classes, 0)} lớp có GT`,
      ],
      [
        "Cấu hình benchmark",
        `imgsz ${formatNumber(ev.imgsz, 0)} · NMS IoU ${formatNumber(ev.nms_iou, 2)}`,
        `AP conf ${formatNumber(ev.ap_conf, 3)} · agnostic NMS ${ev.agnostic_nms ? "bật" : "tắt"} · ${ev.device || "—"}`,
      ],
      [
        "Ngưỡng upload (detector-only)",
        `conf ${formatNumber(upload.conf ?? ev.upload_conf, 2)} · P ${formatNumber(upload.precision)} · R ${formatNumber(upload.recall)}`,
        `mAP50-95 ${formatNumber(upload.map50_95)} · ${formatNumber(upload.missed_total, 0)} sót / ${formatNumber(upload.gt_boxes, 0)} GT · chưa gồm classifier/fallback`,
      ],
      [
        "Cấu hình huấn luyện",
        `${formatNumber(tm.training?.epochs, 0)} epochs · imgsz ${formatNumber(tm.training?.imgsz, 0)} · batch ${formatNumber(tm.training?.batch, 0)}`,
        "Metadata huấn luyện, không dùng để tính mAP.",
      ],
    ];

    if (metricsTableBody) {
      metricsTableBody.innerHTML =
        rows
          .map(
            ([label, value, note]) => `
            <tr>
              <th scope="row">${escapeHtml(label)}</th>
              <td>
                <span class="metric-number">${formatNumber(value)}</span>
                <span class="metric-percent">${formatPercent(value)}</span>
              </td>
              <td class="metric-note">${escapeHtml(note)}</td>
            </tr>
          `
          )
          .join("") +
        infoRows
          .map(
            ([label, value, note]) => `
            <tr>
              <th scope="row">${escapeHtml(label)}</th>
              <td>${escapeHtml(value)}</td>
              <td class="metric-note">${escapeHtml(note)}</td>
            </tr>
          `
          )
          .join("") +
        `
          <tr>
            <th scope="row">Tốc độ xử lý gần nhất</th>
            <td><span class="metric-number" id="metricsLatency">—</span></td>
            <td class="metric-note">Đo trực tiếp từ /api/v1/process ở lần chạy gần nhất.</td>
          </tr>
        `;
      updateLatencyMetric(getState());
    }

    if (metricsSourceNote) {
      metricsSourceNote.textContent = `Nguồn: ${ev.source || "backend/models/metrics.json"} · ${ev.dataset || "—"} · ${ev.images ?? "—"} ảnh / ${ev.gt_boxes ?? "—"} GT box · NMS IoU ${ev.nms_iou ?? "—"} · AP conf ${ev.ap_conf ?? "—"}. Không phải pipeline upload đầy đủ.`;
    }
  }

  function renderBootstrap(boot) {
    if (!boot) return;
    lastBootstrap = boot;
    availableModels = [...new Set((boot.available_models || []).filter(Boolean))].sort((a, b) =>
      a.localeCompare(b, "en")
    );
    renderMetrics(boot);
    renderModelState(getState());
  }

  function syncInferenceControls(params) {
    if (modelImgsz) modelImgsz.value = String(params.yolo_imgsz ?? 640);
    if (modelAgnosticNms) modelAgnosticNms.checked = Boolean(params.agnostic_nms);
  }

  function showSavedHint() {
    if (!inferenceSavedHint) return;
    inferenceSavedHint.hidden = false;
    if (savedHintTimer) window.clearTimeout(savedHintTimer);
    savedHintTimer = window.setTimeout(() => {
      inferenceSavedHint.hidden = true;
    }, 2400);
  }

  async function loadModel(name) {
    if (!name || busy) return;
    setBusy(true);
    setStatus(`Đang nạp trọng số ${name}…`);

    try {
      const data = await loadNamedYoloModel(name);
      if (Array.isArray(data.available_models)) {
        availableModels = [...new Set(data.available_models.filter(Boolean))].sort((a, b) =>
          a.localeCompare(b, "en")
        );
      }

      setHealth({
        online: true,
        yolo_loaded: Boolean(data.yolo_loaded),
        yolo_model_path: data.yolo_path,
        yolo_num_classes: data.yolo_num_classes,
        error: "",
      });

      setStatus(data.message || (data.ok ? "Đã nạp trọng số." : "Không nạp được trọng số."), data.ok ? "ok" : "error");
      renderModelState(getState());

      if (data.ok) {
        showToast(data.message || "Đã nạp trọng số mô hình.", { type: "success" });
        const source = getState().source;
        if (source.file || source.sceneId) runCurrent({ reason: "model-update" });
      } else {
        showToast(data.message || "Không nạp được trọng số mô hình.", { type: "error" });
      }
    } catch (err) {
      setStatus(`Lỗi kết nối khi nạp mô hình: ${err.message}`, "error");
    } finally {
      setBusy(false);
      renderModelState(getState());
    }
  }

  async function uploadModel(file) {
    if (!file || busy) return;
    if (!/\.pt$/i.test(file.name || "")) {
      setStatus("Chỉ hỗ trợ tệp trọng số định dạng .pt của Ultralytics YOLO.", "error");
      return;
    }

    setBusy(true);
    setStatus(`Đang tải lên và nạp trọng số ${file.name}…`);

    try {
      const data = await uploadYoloWeightsFile(file);
      if (Array.isArray(data.available_models)) {
        availableModels = [...new Set(data.available_models.filter(Boolean))].sort((a, b) =>
          a.localeCompare(b, "en")
        );
      }

      setHealth({
        online: true,
        yolo_loaded: Boolean(data.yolo_loaded),
        yolo_model_path: data.yolo_path,
        yolo_num_classes: data.yolo_num_classes,
        error: "",
      });

      setStatus(data.message || (data.ok ? "Đã nạp tệp trọng số." : "Không nạp được tệp trọng số."), data.ok ? "ok" : "error");
      renderModelState(getState());

      if (data.ok) {
        showToast(data.message || "Đã nạp tệp trọng số mới.", { type: "success" });
        const source = getState().source;
        if (source.file || source.sceneId) runCurrent({ reason: "model-update" });
      } else {
        showToast(data.message || "Không nạp được tệp trọng số.", { type: "error" });
      }
    } catch (err) {
      setStatus(`Lỗi kết nối khi tải mô hình: ${err.message}`, "error");
    } finally {
      setBusy(false);
      renderModelState(getState());
    }
  }

  modelUploadBtn?.addEventListener("click", () => modelFileInput?.click());

  modelFileInput?.addEventListener("change", () => {
    const file = modelFileInput.files?.[0];
    modelFileInput.value = "";
    if (file) uploadModel(file);
  });

  modelReloadBestBtn?.addEventListener("click", () => loadModel("best.pt"));

  modelList?.addEventListener("click", (event) => {
    const item = event.target.closest(".model-item");
    if (!item) return;
    loadModel(item.dataset.modelName);
  });

  modelImgsz?.addEventListener("change", () => {
    setParams({ yolo_imgsz: Number(modelImgsz.value) });
    showSavedHint();
  });

  modelAgnosticNms?.addEventListener("change", () => {
    setParams({ agnostic_nms: Boolean(modelAgnosticNms.checked) });
    showSavedHint();
  });

  subscribe((state) => {
    if (state.bootstrap && state.bootstrap !== lastBootstrap) {
      renderBootstrap(state.bootstrap);
    }
    syncInferenceControls(state.params);
    renderModelState(state);
  });

  if (getState().bootstrap) renderBootstrap(getState().bootstrap);
  syncInferenceControls(getState().params);
  renderModelState(getState());

  return {
    onEnter() {
      const state = getState();
      if (state.bootstrap && state.bootstrap !== lastBootstrap) renderBootstrap(state.bootstrap);
      syncInferenceControls(state.params);
      renderModelState(state);
    },
  };
}
