"""Procedurally drawn sign crops for edge-case testing.

These are not photographs: they are simple renderings of sign *types* that
GTSRB does not contain (UK/Ireland/Isle of Man signs, advisory and LED signs),
so the edge-case suite can run anywhere without licensing or privacy concerns.
Each function returns an RGB uint8 image of what a detector would hand to the
classifier: the main roundel or panel, tightly cropped with some background.
"""

from __future__ import annotations

import cv2
import numpy as np

SIZE = 128
WHITE, BLACK = (245, 245, 245), (20, 20, 20)
RED, GREEN = (200, 30, 35), (0, 140, 110)
AMBER, ORANGE, GREY = (255, 170, 0), (245, 150, 40), (95, 95, 95)
BG = (120, 140, 110)


def _canvas(bg=BG) -> np.ndarray:
    img = np.empty((SIZE, SIZE, 3), np.uint8)
    img[:] = bg
    return img


def _centered_text(img, text, cy, scale, color, thickness):
    font = cv2.FONT_HERSHEY_DUPLEX
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.putText(img, text, ((SIZE - w) // 2, cy + h // 2), font, scale, color, thickness, cv2.LINE_AA)


def _dotted_ring(img, center, radius, color, n=48, dot=2):
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        p = (int(center[0] + radius * np.cos(a)), int(center[1] + radius * np.sin(a)))
        cv2.circle(img, p, dot, color, -1, cv2.LINE_AA)


def speed_roundel(value: int, ring=RED) -> np.ndarray:
    """Regulatory limit (red ring). With ``ring=GREEN`` it is the advisory
    "Twenty's Plenty"-style roundel used by some UK communities."""
    img = _canvas()
    c = (SIZE // 2, SIZE // 2)
    cv2.circle(img, c, 56, ring, -1, cv2.LINE_AA)
    cv2.circle(img, c, 44, WHITE, -1, cv2.LINE_AA)
    _centered_text(img, str(value), SIZE // 2, 1.6, BLACK, 4)
    return img


def led_school_roundel(value: int = 20, lit: bool = True) -> np.ndarray:
    """Variable LED school-zone sign: black housing, printed number, LED ring
    and amber flashers that are only illuminated during the active times."""
    img = _canvas()
    cv2.rectangle(img, (4, 4), (SIZE - 5, SIZE - 5), (15, 15, 15), -1)
    c = (SIZE // 2, SIZE // 2 + 4)
    cv2.circle(img, c, 38, WHITE if lit else (190, 190, 190), -1, cv2.LINE_AA)
    _centered_text(img, str(value), c[1], 1.4, BLACK, 4)
    ring = (255, 40, 30) if lit else (55, 55, 55)
    _dotted_ring(img, c, 44, ring)
    _dotted_ring(img, c, 49, ring)
    flash = AMBER if lit else (60, 60, 60)
    for x in (18, SIZE - 18):
        cv2.circle(img, (x, 16), 8, flash, -1, cv2.LINE_AA)
    return img


def national_speed_limit() -> np.ndarray:
    """White disc with a black diagonal band: UK "national speed limit applies",
    Isle of Man "end of restriction" (no limit), close to GTSRB class 32."""
    img = _canvas()
    c = (SIZE // 2, SIZE // 2)
    cv2.circle(img, c, 56, WHITE, -1, cv2.LINE_AA)
    cv2.circle(img, c, 56, BLACK, 2, cv2.LINE_AA)
    band = np.array([[30, 82], [82, 30], [98, 46], [46, 98]], np.int32)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [band], 255)
    disc = np.zeros_like(mask)
    cv2.circle(disc, c, 54, 255, -1)
    img[(mask > 0) & (disc > 0)] = BLACK
    return img


def roadworks_diamond() -> np.ndarray:
    """Irish-style roadworks warning: orange diamond with a worker pictogram."""
    img = _canvas((90, 90, 95))
    c = SIZE // 2
    pts = np.array([[c, 6], [SIZE - 6, c], [c, SIZE - 6], [6, c]], np.int32)
    cv2.fillPoly(img, [pts], ORANGE, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, BLACK, 3, cv2.LINE_AA)
    cv2.circle(img, (c - 4, 40), 7, BLACK, -1, cv2.LINE_AA)
    cv2.line(img, (c - 4, 48), (c + 2, 72), BLACK, 6, cv2.LINE_AA)
    cv2.line(img, (c + 2, 72), (c - 8, 92), BLACK, 5, cv2.LINE_AA)
    cv2.line(img, (c + 2, 72), (c + 12, 90), BLACK, 5, cv2.LINE_AA)
    cv2.line(img, (c - 2, 56), (c + 20, 66), BLACK, 4, cv2.LINE_AA)
    cv2.line(img, (c + 20, 66), (c + 26, 92), BLACK, 3, cv2.LINE_AA)
    return img


def vary(img: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """``n`` randomly perturbed copies: rotation, scale, shift, lighting, blur."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        m = cv2.getRotationMatrix2D(
            (SIZE / 2 + rng.uniform(-6, 6), SIZE / 2 + rng.uniform(-6, 6)),
            rng.uniform(-10, 10),
            rng.uniform(0.85, 1.1),
        )
        v = cv2.warpAffine(img, m, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
        v = np.clip(v.astype(np.float32) * rng.uniform(0.6, 1.2) + rng.normal(0, 4, v.shape), 0, 255)
        v = v.astype(np.uint8)
        if rng.random() < 0.5:
            v = cv2.GaussianBlur(v, (5, 5), rng.uniform(0.5, 1.5))
        out.append(v)
    return np.stack(out)


def ring_colour(img_rgb: np.ndarray) -> str:
    """Cheap colour cue on the outer ring of a roundel: "red", "green" or "none".

    The classifier works on grayscale, so it cannot tell a red regulatory ring
    from a green advisory one. This heuristic restores that one cue.
    """
    h, w = img_rgb.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    ring = (r > 0.62) & (r < 0.92)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[ring]
    sat = hsv[(hsv[:, 1] > 90) & (hsv[:, 2] > 60)]
    if len(sat) < 0.15 * ring.sum():
        return "none"
    hue = sat[:, 0].astype(int)  # OpenCV hue is 0..179
    red = ((hue < 10) | (hue > 165)).sum()
    green = ((hue > 40) & (hue < 95)).sum()
    if max(red, green) < 0.5 * len(sat):
        return "none"
    return "red" if red > green else "green"
