/**
 * Client-side structural similarity (SSIM) between two images returned by the
 * backend (S0 and S2). This is a real measurement on the API image data, not a
 * synthetic/mock metric. Images are downscaled to keep the computation light.
 */

const MAX_SIDE = 256;

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Không tải được ảnh để tính SSIM."));
    img.src = url;
  });
}

function drawGray(img, width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Trình duyệt không hỗ trợ canvas 2D.");

  ctx.drawImage(img, 0, 0, width, height);
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const gray = new Float32Array(width * height);

  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 1) {
    // ITU-R BT.601 luminance
    gray[j] = 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
  }
  return gray;
}

function globalSsim(a, b) {
  if (a.length !== b.length || a.length === 0) return null;

  let sumA = 0;
  let sumB = 0;
  let sumAA = 0;
  let sumBB = 0;
  let sumAB = 0;

  for (let i = 0; i < a.length; i += 1) {
    const va = a[i];
    const vb = b[i];
    sumA += va;
    sumB += vb;
    sumAA += va * va;
    sumBB += vb * vb;
    sumAB += va * vb;
  }

  const n = a.length;
  const meanA = sumA / n;
  const meanB = sumB / n;
  const varA = Math.max(0, sumAA / n - meanA * meanA);
  const varB = Math.max(0, sumBB / n - meanB * meanB);
  const covAB = sumAB / n - meanA * meanB;

  const c1 = (0.01 * 255) ** 2;
  const c2 = (0.03 * 255) ** 2;

  const numerator = (2 * meanA * meanB + c1) * (2 * covAB + c2);
  const denominator = (meanA * meanA + meanB * meanB + c1) * (varA + varB + c2);
  if (!denominator) return null;
  return Math.max(-1, Math.min(1, numerator / denominator));
}

/**
 * Windowed SSIM on downscaled grayscale images (8×8 windows, stride 4).
 * More faithful to the standard local-structure definition than one global
 * mean/variance pair, while still lightweight in the browser.
 */
function windowedSsim(a, b, width, height) {
  const windowSize = 8;
  const stride = 4;
  const c1 = (0.01 * 255) ** 2;
  const c2 = (0.03 * 255) ** 2;
  let total = 0;
  let windows = 0;

  for (let top = 0; top + windowSize <= height; top += stride) {
    for (let left = 0; left + windowSize <= width; left += stride) {
      let sumA = 0;
      let sumB = 0;
      let sumAA = 0;
      let sumBB = 0;
      let sumAB = 0;
      const n = windowSize * windowSize;

      for (let y = top; y < top + windowSize; y += 1) {
        const rowOffset = y * width;
        for (let x = left; x < left + windowSize; x += 1) {
          const idx = rowOffset + x;
          const va = a[idx];
          const vb = b[idx];
          sumA += va;
          sumB += vb;
          sumAA += va * va;
          sumBB += vb * vb;
          sumAB += va * vb;
        }
      }

      const meanA = sumA / n;
      const meanB = sumB / n;
      const varA = Math.max(0, sumAA / n - meanA * meanA);
      const varB = Math.max(0, sumBB / n - meanB * meanB);
      const covAB = sumAB / n - meanA * meanB;

      const numerator = (2 * meanA * meanB + c1) * (2 * covAB + c2);
      const denominator = (meanA * meanA + meanB * meanB + c1) * (varA + varB + c2);
      if (denominator) {
        total += numerator / denominator;
        windows += 1;
      }
    }
  }

  return windows ? Math.max(-1, Math.min(1, total / windows)) : globalSsim(a, b);
}

export async function computeSsim(urlA, urlB) {
  if (!urlA || !urlB) return null;

  const [imgA, imgB] = await Promise.all([loadImage(urlA), loadImage(urlB)]);
  const naturalW = imgA.naturalWidth || imgA.width;
  const naturalH = imgA.naturalHeight || imgA.height;
  if (!naturalW || !naturalH) return null;

  const scale = Math.min(1, MAX_SIDE / Math.max(naturalW, naturalH));
  const width = Math.max(1, Math.round(naturalW * scale));
  const height = Math.max(1, Math.round(naturalH * scale));

  const grayA = drawGray(imgA, width, height);
  const grayB = drawGray(imgB, width, height);
  return windowedSsim(grayA, grayB, width, height);
}
