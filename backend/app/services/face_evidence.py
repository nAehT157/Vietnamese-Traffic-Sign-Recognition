"""Independent shape checks for ambiguous sign faces, in source-crop coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceEvidence:
    shape: str = ""
    symbol: str = ""

    def supports(self, code: str) -> bool:
        if self.symbol:
            return self.symbol == code
        if self.shape == "warning":
            return code.startswith("W.") and code != "W.208"
        if self.shape == "blue_disc":
            return code.startswith(("R.30", "R.31"))
        if self.shape == "blue_panel":
            return code.startswith(("I.", "R.4"))
        return False


def _arrow(ink: np.ndarray) -> str:
    """Find a vertical shaft and horizontal arm, allowing a gap from the red slash."""
    # Coordinates below are fractions of the detected ring, sampled on a 64px grid.
    y, x = np.ogrid[:64, :64]
    dark = ink & ((x - 31.5)**2 + (y - 31.5)**2 < 25**2)
    if not 0.025 < dark.mean() < 0.19:
        return ""
    profile = dark[18:51, 17:47].sum(axis=0)
    shaft = 17 + int(profile.argmax())
    if profile.max() < 19:
        return ""
    # The lower part of a straight arrow must continue below the junction.
    column = dark[:, shaft-3:shaft+4]
    if column[41:53].sum() < 12 or column[12:23].sum() < 8:
        return ""
    left, right = dark[23:45, :shaft-6], dark[23:45, shaft+7:]
    def arm(region: np.ndarray) -> bool:
        return bool(region.sum() >= 27 and region.any(axis=0).sum() >= 9
                    and region.sum(axis=1).max() >= 6)
    if arm(left) and right.sum() < 18:
        return "P.138"
    if arm(right) and left.sum() < 18:
        return "P.139"
    return ""


def _blue_symbol(white: np.ndarray) -> str:
    """Distinguish blue-disc arrow variants from plain blue discs and panels.

    The sign face is normalised to 64x64.  R.308b carries a central vertical
    arrow shaft, an arrowhead at the top, a wide horizontal bar across both
    sides in the middle-upper half, and a right branch below the bar.  R.308a
    has the crossing bar much lower, R.301f only has a right arm from an
    off-centre shaft, and plain blue discs have no such structure.
    """
    if white is None or white.shape[:2] != (64, 64):
        return ""
    yy, xx = np.ogrid[:64, :64]
    m = white & (((xx - 31.5) ** 2 + (yy - 31.5) ** 2) <= 26.0 ** 2)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        m.astype(np.uint8)
    )
    keep = np.zeros_like(m)
    for i in range(1, count):
        if int(stats[i, cv2.CC_STAT_AREA]) >= 8:
            keep |= labels == i
    m = keep
    if not m.any():
        return ""

    candidates: list[tuple[int, int]] = []
    for x in range(12, 52):
        x1, x2 = max(0, x - 2), min(64, x + 3)
        top = int(m[8:24, x1:x2].any(axis=1).sum())
        bottom = int(m[36:55, x1:x2].any(axis=1).sum())
        if top >= 9 and bottom >= 9:
            score = int(m[8:26, x1:x2].sum() + m[35:56, x1:x2].sum())
            candidates.append((score, x))
    if not candidates:
        return ""
    _score, shaft = max(candidates)

    left = m[:, :max(0, shaft - 5)].sum(axis=1)
    right = m[:, min(64, shaft + 6):].sum(axis=1)
    total = m.sum(axis=1)

    def groups(rows: np.ndarray) -> list[tuple[int, int]]:
        if len(rows) == 0:
            return []
        out: list[tuple[int, int]] = []
        start = prev = int(rows[0])
        for value in rows[1:]:
            y = int(value)
            if y - prev <= 2:
                prev = y
            else:
                out.append((start, prev))
                start = prev = y
        out.append((start, prev))
        return out

    both = np.where((left >= 3) & (right >= 4) & (total >= 18))[0]
    bar_groups = groups(both)
    bar = max(bar_groups, key=lambda g: int(total[g[0]:g[1] + 1].sum())) if bar_groups else None
    top_ys = np.where(
        m[:, max(0, shaft - 5):min(64, shaft + 6)].any(axis=1)
    )[0]
    top_min = int(top_ys.min()) if len(top_ys) else 99

    if 24 <= shaft <= 37 and top_min <= 16 and bar is not None:
        y0, y1 = bar
        bar_center = (y0 + y1) / 2.0
        bar_width = int(total[y0:y1 + 1].max())
        bar_height = y1 - y0 + 1
        below = m[y1 + 1:min(64, y1 + 14), min(64, shaft + 6):]
        above = m[max(0, y0 - 10):y0, min(64, shaft + 6):]
        left_below = m[y1 + 1:min(64, y1 + 14), :max(0, shaft - 5)]
        rb_below = int(below.sum())
        rb_above = int(above.sum())
        lb_below = int(left_below.sum())
        shaft_cols = np.where(m[18:24].sum(axis=0) >= 3)[0]
        shaft_width = int(len(shaft_cols))
        head_width = int(m[8:19].sum(axis=1).max())
        if (
            24 <= bar_center <= 40
            and bar_width >= 27
            and bar_height <= 12
            and rb_below >= 12
            and rb_above <= 20
            and lb_below <= 12
            and head_width >= shaft_width * 1.35
        ):
            return "R.308b"
        if 41 <= bar_center <= 53 and bar_width >= 28 and rb_above >= 25 and rb_below <= 12:
            return "R.308a"

    # R.301f: off-centre left shaft with a right-pointing arm only.
    if 12 <= shaft <= 23 and top_min <= 18:
        right_rows = np.where((right >= 15) & (left <= 2))[0]
        arm_groups = groups(right_rows)
        if arm_groups:
            arm = max(arm_groups, key=lambda g: int(right[g[0]:g[1] + 1].sum()))
            if 23 <= (arm[0] + arm[1]) / 2.0 <= 42 and int(right[arm[0]:arm[1] + 1].max()) >= 24:
                return "R.301f"
    return ""


def inspect_face(crop: np.ndarray) -> FaceEvidence:
    """Return no evidence on small, clipped, noisy or ambiguous contours."""
    if min(crop.shape[:2]) < 32:
        return FaceEvidence()
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    red = ((hue < 12) | (hue > 166)) & (sat > 90) & (val > 95)
    blue = (hue >= 88) & (hue <= 134) & (sat > 80) & (val > 75)
    for mask in (red, blue):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contour)
        extent = cv2.contourArea(contour) / (w * h)
        if min(w, h) < 28 or w*h < mask.size * 0.33 or not 0.74 < w/h < 1.48:
            continue
        face = cv2.resize(hsv[y:y+h, x:x+w], (64, 64), interpolation=cv2.INTER_NEAREST)
        fh, fs, fv = cv2.split(face)
        if mask is blue:
            white = (fs < 80) & (fv > 155)
            if not 0.025 < white[8:56, 8:56].mean() < 0.60:
                continue
            if extent > 0.88:
                return FaceEvidence("blue_panel")
            if 0.69 < extent < 0.84 and 0.83 < w/h < 1.2:
                return FaceEvidence("blue_disc", _blue_symbol(white))
            continue
        ink = (fv < 130) & (fs < 165)
        if 0.68 < extent < 0.85 and 0.82 < w/h < 1.21:
            return FaceEvidence("red_ring", _arrow(ink))
        if not 0.39 < extent < 0.63:
            continue
        polygon = cv2.approxPolyDP(contour, 0.05 * cv2.arcLength(contour, True), True)
        warm = (fh >= 12) & (fh <= 40) & (fs > 90) & (fv > 110)
        if len(polygon) != 3 or warm[23:42, 23:41].mean() < 0.29:
            continue
        points = polygon[:, 0, :] - [x, y]
        top = points[points[:, 1] < h*0.22]
        bottom = points[points[:, 1] > h*0.78]
        if len(top) == 2 and len(bottom) == 1 and abs(bottom[0, 0]/w - .5) < .21:
            if ink[15:35, 22:42].mean() < .03:
                return FaceEvidence("inverted_triangle", "W.208")
        if len(top) == 1 and len(bottom) == 2:
            # A curved arrow has one stem below the bend. Road narrowing
            # has two distinct lane boundaries at the same height.
            stem = ink[37:51, 15:49]
            columns = np.flatnonzero(stem.sum(axis=0) >= 9)
            if len(columns) and np.ptp(columns) < 8:
                centre = int(np.median(columns)) + 15
                curve = ink[18:37]
                left = curve[:, 14:centre-3].sum()
                right = curve[:, centre+4:50].sum()
                ink_density = float(ink.mean())
                # W.202 (reverse curve) and W.203 (narrowing) carry more ink
                # than the single W.201 stroke; keep them as generic warning.
                if ink_density <= 0.052 and left >= 5 and right <= left + 2:
                    return FaceEvidence("warning", "W.201a")
                if ink_density <= 0.052 and right >= 5 and left <= right + 2:
                    return FaceEvidence("warning", "W.201b")
            return FaceEvidence("warning")
    return FaceEvidence()
