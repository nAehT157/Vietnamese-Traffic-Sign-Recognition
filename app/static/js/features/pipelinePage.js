import { DEFAULT_PARAMS, getState, modelInputUrl, paramsChanged, setParams, subscribe } from "../core/appState.js";
import { runCurrent, selectFile } from "../core/runner.js";

const $ = id => document.getElementById(id);
const controls = [
  ["diameter", "Đường kính (px)", 3, 11, 2, ["E1", "E4"]],
  ["sigma_color", "Sigma màu", 1, 150, 1, ["E1", "E4"]],
  ["sigma_space", "Sigma không gian", 1, 150, 1, ["E1", "E4"]],
  ["clip_limit", "Giới hạn tương phản", 0.5, 8, 0.1, ["E2", "E4"]],
  ["grid", "Số ô mỗi chiều", 2, 16, 1, ["E2", "E4"]],
  ["gamma", "Gamma", 0.2, 3, 0.1, ["E3"]],
];

function showControls(params) {
  const container = $("filterControls");
  if (container.dataset.mode !== params.experiment) {
    container.dataset.mode = params.experiment;
    container.replaceChildren();
    for (const [key, label, min, max, step, modes] of controls) {
      if (!modes.includes(params.experiment)) continue;
      container.insertAdjacentHTML("beforeend", `
        <label for="${key}">${label}<output id="${key}Value"></output></label>
        <input type="range" id="${key}" min="${min}" max="${max}" step="${step}">`);
      $(key).oninput = () => setParams({ [key]: Number($(key).value) });
    }
    if (params.experiment === "E3") {
      container.insertAdjacentHTML("beforeend", "<small>Gamma dưới 1 làm sáng ảnh, trên 1 làm tối ảnh.</small>");
    }
  }
  for (const input of container.querySelectorAll("input")) {
    input.value = params[input.id];
    $(input.id + "Value").value = input.value;
  }
}

function histogram(left, right, leftName, rightName) {
  const peak = Math.max(...left, ...right);
  for (const [side, bins, label] of [["Left", left, leftName], ["Right", right, rightName]]) {
    $("hist" + side).textContent = label;
    const line = bins.map((n, i) => `L${i * 3 + 1.5} ${99 - n * 98 / peak}`).join(" ");
    $("curve" + side).setAttribute("d", "M0 100 " + line + " L768 100 Z");
  }
  $("histPeak").textContent = "Đỉnh thang đo · " + peak.toLocaleString("vi-VN") + " điểm ảnh";
}

function label(result, stage) {
  const p = result.params;
  const steps = [p.experiment === "E6" ? "E6 (" + p.sahi_filter + ")" : p.experiment];
  if (result.sahi && ["S3", "S4"].includes(stage)) {
    steps.push(`${p.slice_size} px / ${Math.round(p.slice_overlap * 100)}% / IoU ${p.merge_iou}`);
  }
  if (result.stages.S1) steps.push(`d=${p.diameter}, σc=${p.sigma_color}, σs=${p.sigma_space}`);
  if (stage !== "S1" && result.stages.S2) {
    steps.push((result.sahi?.filter || p.experiment) === "E3" ? `γ=${p.gamma}` : `Clip ${p.clip_limit}, ${p.grid}×${p.grid}`);
  }
  if (stage === "S4") steps.push(`${result.detections.length} biển · Conf ${p.yolo_conf.toFixed(2)} · IoU ${p.yolo_iou.toFixed(2)}`);
  return steps.join(" · ");
}

function inputStage(result) {
  return result.stages.S2 ? "S2" : result.stages.S1 ? "S1" : "S0";
}

export function initPipelinePage() {
  const images = $("analysisImages");
  const split = $("analysisSplit");
  const pin = $("analysisPin");
  let reference = null;
  let activeSource;
  let stage = "S4";

  function render() {
    const { source, params, running, lastResult: result, lastError, health } = getState();
    if (activeSource !== source) {
      reference = null;
      activeSource = source;
      $("analysisFile").textContent = source.label;
      if (source.previewUrl) $("analysisBefore").src = source.previewUrl;
      else $("analysisBefore").removeAttribute("src");
      stage = "S4";
    }
    $("analysisExperiment").value = params.experiment;
    const sliced = ["E5", "E6"].includes(params.experiment);
    $("sahiOptions").hidden = !sliced;
    $("sahiFilterGroup").hidden = params.experiment !== "E6";
    $("sahiFilter").value = params.sahi_filter;
    $("sliceSize").value = params.slice_size;
    $("sliceOverlap").value = params.slice_overlap * 100;
    $("sliceOverlap").title = "Tỉ lệ yêu cầu. Vùng sát mép ảnh có thể chồng lấn nhiều hơn.";
    $("overlapValue").value = Math.round(params.slice_overlap * 100) + "%";
    $("mergeIou").value = params.merge_iou;
    $("mergeValue").value = params.merge_iou.toFixed(2);
    showControls(params.experiment === "E6" ? { ...params, experiment: params.sahi_filter } : params);
    $("analysisConf").value = params.yolo_conf;
    $("analysisIou").value = params.yolo_iou;
    $("confidenceValue").value = params.yolo_conf.toFixed(2);
    $("iouValue").value = params.yolo_iou.toFixed(2);
    $("analysisRun").disabled = running || !source.file || !health.yolo_loaded;
    pin.disabled = running || !result;
    pin.textContent = reference ? "Dùng lại ảnh gốc" : "Giữ kết quả làm mốc";
    const wipe = $("analysisMode").value === "wipe";
    images.classList.toggle("wipe", wipe && !!result);
    images.classList.toggle("source-only", !result);
    images.hidden = !source.previewUrl;
    $("analysisAfter").hidden = $("analysisStages").hidden = $("lightness").hidden = !result;
    split.hidden = !result || !wipe;
    $("analysisStatus").textContent = running ? "Đang nhận diện…" : lastError || health.error ||
      (!source.file ? "Chọn ảnh để bắt đầu so sánh." : !result ? "Chạy nhận diện để xem kết quả." :
        paramsChanged(result.params, params) ? "Cấu hình đã thay đổi. Chạy lại để cập nhật kết quả." :
        `${result.resolution.width} × ${result.resolution.height} px · Tiền xử lý ${result.timing.preprocessing_ms.toFixed(1)} ms · Tổng ${result.timing.total_ms.toFixed(1)} ms`);
    $("sliceSummary").hidden = !result?.sahi;
    if (result?.sahi) {
      const count = result.sahi.regions.length;
      const detail = count === 1 ? "Ảnh nằm gọn trong một vùng" :
        `${result.candidate_count} hộp trước ghép → ${result.detections.length} hộp sau ghép`;
      $("sliceSummary").textContent = `${count} vùng · ${detail} · Suy luận và ghép hộp ${result.timing.inference_ms.toFixed(1)} ms`;
    }
    if (!result) {
      $("analysisLeft").textContent = source.file ? "S0 · Ảnh gốc" : "";
      $("analysisRight").textContent = "";
      if (source.previewUrl && $("analysisBefore").src !== source.previewUrl) {
        $("analysisBefore").src = source.previewUrl;
      }
      $("analysisAfter").removeAttribute("src");
      return;
    }

    if (["S1", "S2"].includes(stage) && !result.stages[stage]) stage = "S3";
    const titles = { S1: "Bilateral", S2: (result.sahi?.filter || result.params.experiment) === "E3" ? "Gamma" : "CLAHE" };
    for (const button of $("analysisStages").children) {
      const key = button.dataset.stage;
      if (key === "S3") button.textContent = result.sahi ? "S3 · Vùng SAHI" : "S3 · Đầu vào YOLO";
      if (titles[key]) {
        button.disabled = !result.stages[key];
        button.textContent = key + " · " + (button.disabled ? "Bỏ qua" : titles[key]);
      }
      button.setAttribute("aria-pressed", String(stage === key));
    }

    const leftKey = reference ? inputStage(reference) : "S0";
    const rightKey = result.stages[stage] ? stage : inputStage(result);
    function preview(run, step) {
      if (step === "S4") return run.annotated_url;
      if (step === "S3" && run.sahi) return run.regions_url;
      return run.stages[step] || modelInputUrl(run, source);
    }
    const leftUrl = reference && preview(reference, stage === "S4" ? "S4" : stage === "S3" ? "S3" : "input");
    const rightUrl = preview(result, stage);
    $("analysisLeft").textContent = reference ? label(reference, stage === "S4" ? "S4" : "S3") : "S0 · Ảnh gốc";
    $("analysisRight").textContent = label(result, stage);
    histogram(reference ? reference.histograms[leftKey] : result.histograms.S0, result.histograms[rightKey],
      reference ? reference.params.experiment + " · Mốc" : "Ảnh gốc",
      result.params.experiment + " · " + (stage === "S4" ? "Đầu vào YOLO" : stage));
    for (const [id, url] of [["analysisBefore", leftUrl || source.previewUrl], ["analysisAfter", rightUrl]]) {
      if ($(id).getAttribute("src") !== url) $(id).src = url;
    }
  }

  $("analysisUpload").onchange = event => {
    const file = event.target.files[0];
    if (file) selectFile(file);
    event.target.value = "";
  };
  $("analysisExperiment").onchange = event => setParams({ experiment: event.target.value });
  $("sahiFilter").onchange = event => setParams({ sahi_filter: event.target.value });
  $("sliceSize").onchange = event => setParams({ slice_size: Number(event.target.value) });
  $("sliceOverlap").oninput = event => setParams({ slice_overlap: Number(event.target.value) / 100 });
  $("mergeIou").oninput = event => setParams({ merge_iou: Number(event.target.value) });
  $("analysisConf").oninput = event => setParams({ yolo_conf: Number(event.target.value) });
  $("analysisIou").oninput = event => setParams({ yolo_iou: Number(event.target.value) });
  $("analysisReset").onclick = () => setParams(DEFAULT_PARAMS);
  $("analysisRun").onclick = () => runCurrent();
  for (const button of $("analysisStages").children) {
    button.onclick = () => { stage = button.dataset.stage; render(); };
  }
  pin.onclick = () => {
    reference = reference ? null : getState().lastResult;
    render();
  };
  $("analysisMode").onchange = render;
  split.oninput = () => images.style.setProperty("--split", split.value + "%");
  subscribe(render);
  render();
  return { onEnter: render };
}
