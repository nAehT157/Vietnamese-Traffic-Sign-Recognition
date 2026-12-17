/**
 * Overlay tương tác cho ảnh S4: hover dòng kết quả → tô vàng box trên ảnh,
 * và hover box trên ảnh → highlight dòng kết quả tương ứng.
 */

import { displayCode, displayName } from "./detectionLedger.js";

const ACTIVE_CLASS = "is-active";
const LINKED_CLASS = "is-linked";

export function createDetectionOverlay({ frame, image, overlay, list }) {
  if (!frame || !image || !overlay) {
    return { sync() {}, clear() {}, reposition() {}, bindList() {} };
  }

  let detections = [];
  let resolution = { width: 0, height: 0 };
  let boxes = [];
  let activeIndex = -1;

  function clearActive() {
    activeIndex = -1;
    boxes.forEach((box) => box.classList.remove(ACTIVE_CLASS));
    overlay.classList.remove("has-active");
    list?.querySelectorAll(`.detection-row.${LINKED_CLASS}`).forEach((row) => {
      row.classList.remove(LINKED_CLASS);
    });
  }

  function setActive(index) {
    if (!Number.isInteger(index) || index < 0 || index >= boxes.length) {
      clearActive();
      return;
    }
    activeIndex = index;
    boxes.forEach((box, i) => box.classList.toggle(ACTIVE_CLASS, i === index));
    overlay.classList.add("has-active");
    list?.querySelectorAll(".detection-row").forEach((row) => {
      row.classList.toggle(LINKED_CLASS, Number(row.dataset.detIndex) === index);
    });
  }

  function reposition() {
    if (!detections.length || !resolution.width || !resolution.height) return;
    if (image.hidden || !image.naturalWidth) {
      overlay.hidden = true;
      return;
    }
    const frameRect = frame.getBoundingClientRect();
    const imageRect = image.getBoundingClientRect();
    if (!imageRect.width || !imageRect.height) {
      overlay.hidden = true;
      return;
    }
    overlay.hidden = false;
    const naturalW = image.naturalWidth || resolution.width;
    const naturalH = image.naturalHeight || resolution.height;
    const fit = Math.min(imageRect.width / naturalW, imageRect.height / naturalH);
    const displayW = naturalW * fit;
    const displayH = naturalH * fit;
    const displayX = imageRect.left + (imageRect.width - displayW) / 2;
    const displayY = imageRect.top + (imageRect.height - displayH) / 2;
    const sx = displayW / resolution.width;
    const sy = displayH / resolution.height;
    const offsetX = displayX - frameRect.left;
    const offsetY = displayY - frameRect.top;

    boxes.forEach((box, i) => {
      const bbox = detections[i]?.bbox_px;
      if (!Array.isArray(bbox) || bbox.length < 4) {
        box.hidden = true;
        return;
      }
      const [x1, y1, x2, y2] = bbox.map(Number);
      const left = offsetX + Math.min(x1, x2) * sx;
      const top = offsetY + Math.min(y1, y2) * sy;
      const width = Math.max(8, Math.abs(x2 - x1) * sx);
      const height = Math.max(8, Math.abs(y2 - y1) * sy);
      box.hidden = false;
      box.style.left = `${left}px`;
      box.style.top = `${top}px`;
      box.style.width = `${width}px`;
      box.style.height = `${height}px`;
    });
  }

  function bindList() {
    if (!list) return;
    list.querySelectorAll(".detection-row").forEach((row) => {
      if (row.dataset.overlayBound === "1") return;
      row.dataset.overlayBound = "1";
      const index = Number(row.dataset.detIndex);
      row.addEventListener("mouseenter", () => setActive(index));
      row.addEventListener("mouseleave", clearActive);
      row.addEventListener("focusin", () => setActive(index));
      row.addEventListener("focusout", clearActive);
    });
  }

  function sync(nextDetections, nextResolution) {
    detections = Array.isArray(nextDetections) ? nextDetections : [];
    resolution = nextResolution || { width: 0, height: 0 };
    boxes = [];
    clearActive();
    overlay.replaceChildren();
    if (!detections.length) {
      overlay.hidden = true;
      return;
    }
    const fragment = document.createDocumentFragment();
    detections.forEach((det, index) => {
      const box = document.createElement("button");
      box.type = "button";
      box.className = "detect-box";
      box.dataset.detIndex = String(index);
      const shownCode = displayCode(det);
      box.setAttribute("aria-label", `Biển ${shownCode || ""} — ${displayName(det)}`);
      const label = document.createElement("span");
      label.className = "detect-box-label";
      label.textContent = shownCode || "";
      box.append(label);
      box.addEventListener("mouseenter", () => setActive(index));
      box.addEventListener("mouseleave", clearActive);
      box.addEventListener("focus", () => setActive(index));
      box.addEventListener("blur", clearActive);
      box.addEventListener("click", (event) => {
        event.preventDefault();
        setActive(index);
        const row = list?.querySelector(`.detection-row[data-det-index="${index}"]`);
        if (row) {
          row.open = true;
          row.scrollIntoView({ block: "nearest", behavior: "smooth" });
        }
      });
      boxes.push(box);
      fragment.append(box);
    });
    overlay.append(fragment);
    overlay.hidden = false;
    reposition();
    bindList();
  }

  function clear() {
    detections = [];
    resolution = { width: 0, height: 0 };
    boxes = [];
    clearActive();
    overlay.replaceChildren();
    overlay.hidden = true;
  }

  const repositionHandler = () => window.requestAnimationFrame(reposition);
  window.addEventListener("resize", repositionHandler);
  image.addEventListener("load", repositionHandler);
  if (typeof ResizeObserver !== "undefined") {
    const observer = new ResizeObserver(repositionHandler);
    observer.observe(frame);
    observer.observe(image);
  }

  return { sync, clear, reposition, bindList };
}
