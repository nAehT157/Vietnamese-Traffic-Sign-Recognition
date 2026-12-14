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
                return FaceEvidence("blue_disc")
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
