/**
 * Map a detection in API image coordinates (e.g. 960×540 capture canvas) to
 * the displayed canvas using the active cover transform. Pure helper so the
 * coordinate-space fix can be unit-tested without a DOM.
 */
export function canvasBoxFromDetection(box, meta) {
  if (!Array.isArray(box) || box.length < 4 || !meta) return null;
  const coordWidth = Number(meta.coordWidth);
  const coordHeight = Number(meta.coordHeight);
  if (!(coordWidth > 0) || !(coordHeight > 0)) return null;
  const scaleX = Number(meta.drawWidth) / coordWidth;
  const scaleY = Number(meta.drawHeight) / coordHeight;
  if (!Number.isFinite(scaleX) || !Number.isFinite(scaleY)) return null;
  const x1 = Number(meta.drawX) + Number(box[0]) * scaleX;
  const y1 = Number(meta.drawY) + Number(box[1]) * scaleY;
  const x2 = Number(meta.drawX) + Number(box[2]) * scaleX;
  const y2 = Number(meta.drawY) + Number(box[3]) * scaleY;
  if (![x1, y1, x2, y2].every(Number.isFinite)) return null;
  return { x1, y1, x2, y2 };
}
