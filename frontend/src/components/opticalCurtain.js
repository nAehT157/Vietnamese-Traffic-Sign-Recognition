/**
 * Optical Proofing Bench Component: Split-Curtain Slider & Side-by-Side Mode.
 */

export function initOpticalCurtain() {
  const curtainStage = document.getElementById("curtainStage");
  const sideBySideStage = document.getElementById("sideBySideStage");
  const curtainBeforeWrap = document.getElementById("curtainBeforeWrap");
  const curtainDivider = document.getElementById("curtainDivider");
  const modeCurtainBtn = document.getElementById("modeCurtainBtn");
  const modeSideBtn = document.getElementById("modeSideBtn");

  let curtainPercent = 50;
  let dragging = false;

  function setCurtainPercent(pct) {
    const clamped = Math.max(5, Math.min(95, pct));
    curtainPercent = clamped;
    curtainBeforeWrap.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    curtainDivider.style.left = `${clamped}%`;
    curtainDivider.setAttribute("aria-valuenow", String(Math.round(clamped)));
  }

  function updateFromClientX(clientX) {
    const rect = curtainStage.getBoundingClientRect();
    if (rect.width <= 0) return;
    setCurtainPercent(((clientX - rect.left) / rect.width) * 100);
  }

  curtainStage.addEventListener("pointerdown", (e) => {
    dragging = true;
    curtainStage.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  });

  curtainStage.addEventListener("pointermove", (e) => {
    if (dragging) updateFromClientX(e.clientX);
  });

  curtainStage.addEventListener("pointerup", () => {
    dragging = false;
  });

  curtainDivider.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setCurtainPercent(curtainPercent - 5);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setCurtainPercent(curtainPercent + 5);
    }
  });

  modeCurtainBtn.addEventListener("click", () => {
    modeCurtainBtn.setAttribute("aria-pressed", "true");
    modeSideBtn.setAttribute("aria-pressed", "false");
    curtainStage.hidden = false;
    sideBySideStage.hidden = true;
  });

  modeSideBtn.addEventListener("click", () => {
    modeCurtainBtn.setAttribute("aria-pressed", "false");
    modeSideBtn.setAttribute("aria-pressed", "true");
    curtainStage.hidden = true;
    sideBySideStage.hidden = false;
  });

  setCurtainPercent(50);
}
