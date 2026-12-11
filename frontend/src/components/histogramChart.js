/**
 * Responsive Luminance & RGB Channel Histogram SVG Component.
 */

export function renderHistogramSvg(svgEl, hist) {
  if (!svgEl) return;
  if (!hist) {
    svgEl.innerHTML = "";
    return;
  }
  const W = 640;
  const H = 82;
  const padY = 6;

  function buildPath(values, closeArea = false) {
    const n = values.length;
    const pts = values.map((v, i) => {
      const x = (i / Math.max(1, n - 1)) * W;
      const y = H - padY - v * (H - padY * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    if (closeArea) {
      return `M 0,${H} L ${pts.join(" L ")} L ${W},${H} Z`;
    }
    return `M ${pts.join(" L ")}`;
  }

  const stops = [160, 320, 480]
    .map((x) => `<line x1="${x}" y1="0" x2="${x}" y2="${H}" stroke="#e2e9e6" stroke-width="1"/>`)
    .join("");

  svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svgEl.innerHTML = `
    ${stops}
    <line x1="0" y1="${H * 0.5}" x2="${W}" y2="${H * 0.5}" stroke="#dce4e0" stroke-width="1" stroke-dasharray="4 4"/>
    <path d="${buildPath(hist.lum_after, true)}" fill="rgba(11, 59, 46, 0.12)"/>
    <path d="${buildPath(hist.lum_before)}" fill="none" stroke="#7b8f87" stroke-width="1.5" stroke-dasharray="4 3"/>
    <path d="${buildPath(hist.red)}" fill="none" stroke="rgba(200, 30, 30, 0.55)" stroke-width="1.2"/>
    <path d="${buildPath(hist.blue)}" fill="none" stroke="rgba(0, 80, 168, 0.55)" stroke-width="1.2"/>
    <path d="${buildPath(hist.lum_after)}" fill="none" stroke="#0b3b2e" stroke-width="2.1"/>
  `;
}
