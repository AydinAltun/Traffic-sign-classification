"""Synthetic training images for sign types that GTSRB does not contain.

No openly licensed, commercially usable photo set of UK / Irish / Isle of Man
sign crops was available, so these classes are learnt from procedurally drawn
signs with heavy domain randomisation (fonts, ring widths, perspective,
lighting, blur, noise, backgrounds). Everything is generated locally; no
third-party images are used.

The renderer here uses TrueType fonts through Pillow. The edge-case suite in
:mod:`tsr.signs` uses OpenCV's built-in vector fonts and different geometry,
so it serves as a held-out rendering style.

    python -m tsr.synth --out data/synth.npz --per-class 1500
"""

from __future__ import annotations

import argparse
import glob
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tsr import regional as R

CANVAS = 96
OUT = 32

FONT_GLOBS = [
    "/usr/share/fonts/**/*Bold*.ttf",
    "/usr/share/fonts/**/*Bold*.otf",
    "/Library/Fonts/*Bold*.ttf",
    "/System/Library/Fonts/Supplemental/*Bold*.ttf",
    "C:/Windows/Fonts/*bd.ttf",
]
_EXCLUDE = ("Italic", "Oblique", "Mono", "Serif", "Condensed", "Narrow")


def available_fonts(limit: int = 12) -> list[str]:
    paths = sorted({p for g in FONT_GLOBS for p in glob.glob(g, recursive=True)})
    paths = [p for p in paths if not any(x in Path(p).name for x in _EXCLUDE)]
    return paths[:limit]


class Fonts:
    def __init__(self):
        self.paths = available_fonts()

    def get(self, rng: np.random.Generator, size: int):
        if self.paths:
            return ImageFont.truetype(self.paths[rng.integers(len(self.paths))], size)
        return ImageFont.load_default(size=size)


FONTS = Fonts()


def _rgba() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def _jitter(rng, rgb, amount=25):
    return tuple(int(np.clip(c + rng.integers(-amount, amount + 1), 0, 255)) for c in rgb)


def _number(draw, rng, text, center, size, fill):
    font = FONTS.get(rng, size)
    draw.text(center, text, font=font, fill=fill, anchor="mm")


def roundel(rng, value: int, ring_rgb=(200, 30, 35)) -> Image.Image:
    img, d = _rgba()
    m = 6
    d.ellipse([m, m, CANVAS - m, CANVAS - m], fill=_jitter(rng, ring_rgb, 20) + (255,))
    w = int((CANVAS - 2 * m) * rng.uniform(0.08, 0.14))
    d.ellipse([m + w, m + w, CANVAS - m - w, CANVAS - m - w], fill=_jitter(rng, (245, 245, 245), 10) + (255,))
    _number(
        d,
        rng,
        str(value),
        (CANVAS / 2, CANVAS / 2 + rng.uniform(-2, 2)),
        int(rng.uniform(30, 40)),
        (15, 15, 15),
    )
    return img


def led_roundel(rng, value: int, lit: bool) -> Image.Image:
    img, d = _rgba()
    d.rectangle([2, 2, CANVAS - 3, CANVAS - 3], fill=_jitter(rng, (18, 18, 18), 10) + (255,))
    c, r_disc = CANVAS / 2, CANVAS * rng.uniform(0.27, 0.31)
    disc = (240, 240, 240) if lit else _jitter(rng, (185, 185, 185), 25)
    d.ellipse([c - r_disc, c - r_disc, c + r_disc, c + r_disc], fill=disc + (255,))
    _number(d, rng, str(value), (c, c), int(rng.uniform(24, 32)), (15, 15, 15))
    dot = (255, 45, 30) if lit else _jitter(rng, (60, 60, 60), 15)
    for ring_r in (r_disc + 5, r_disc + 10):
        for a in np.linspace(0, 2 * np.pi, int(rng.integers(36, 56)), endpoint=False):
            x, y = c + ring_r * np.cos(a), c + ring_r * np.sin(a)
            d.ellipse([x - 1.6, y - 1.6, x + 1.6, y + 1.6], fill=dot + (255,))
    if rng.random() < 0.8:
        fl = (255, 170, 0) if lit else (65, 65, 65)
        for x in (12, CANVAS - 12):
            d.ellipse([x - 6, 6, x + 6, 18], fill=fl + (255,))
    return img


def national_limit(rng) -> Image.Image:
    img, d = _rgba()
    m = 6
    d.ellipse([m, m, CANVAS - m, CANVAS - m], fill=(245, 245, 245, 255), outline=(20, 20, 20, 255), width=2)
    band = Image.new("L", (CANVAS, CANVAS), 0)
    bd = ImageDraw.Draw(band)
    w = rng.uniform(9, 14)
    c = CANVAS / 2
    pts = [
        (c - 30 - w, c + 30 - w),
        (c + 30 - w, c - 30 - w),
        (c + 30 + w, c - 30 + w),
        (c - 30 + w, c + 30 + w),
    ]
    bd.polygon(pts, fill=255)
    disc = Image.new("L", (CANVAS, CANVAS), 0)
    ImageDraw.Draw(disc).ellipse([m + 2, m + 2, CANVAS - m - 2, CANVAS - m - 2], fill=255)
    mask = Image.fromarray(np.minimum(np.array(band), np.array(disc)))
    img.paste((20, 20, 20, 255), (0, 0), mask)
    return img


def roadworks_diamond(rng) -> Image.Image:
    img, d = _rgba()
    c, m = CANVAS / 2, 4
    pts = [(c, m), (CANVAS - m, c), (c, CANVAS - m), (m, c)]
    d.polygon(pts, fill=_jitter(rng, (245, 150, 40), 20) + (255,), outline=(20, 20, 20, 255), width=3)
    k = (20, 20, 20, 255)
    ox, oy = rng.uniform(-5, 5), rng.uniform(-3, 3)
    d.ellipse([c - 10 + ox, 26 + oy, c + 2 + ox, 38 + oy], fill=k)
    d.line([(c - 4 + ox, 38 + oy), (c + 2 + ox, 58 + oy)], fill=k, width=6)
    d.line([(c + 2 + ox, 58 + oy), (c - 10 + ox, 74 + oy)], fill=k, width=5)
    d.line([(c + 2 + ox, 58 + oy), (c + 12 + ox, 72 + oy)], fill=k, width=5)
    if rng.random() < 0.7:  # shovel
        d.line([(c - 2 + ox, 44 + oy), (c + 20 + ox, 52 + oy)], fill=k, width=3)
        d.polygon([(c + 18 + ox, 52 + oy), (c + 26 + ox, 70 + oy), (c + 14 + ox, 70 + oy)], fill=k)
    return img


def other_sign(rng) -> Image.Image:
    """Negatives: signs and plates that are *not* in the class set."""
    img, d = _rgba()
    kind = rng.integers(5)
    if kind == 0:  # text plate (white / green / brown / blue)
        bg = [(245, 245, 245), (0, 110, 60), (120, 70, 40), (20, 60, 160)][rng.integers(4)]
        fg = (15, 15, 15) if bg == (245, 245, 245) else (245, 245, 245)
        d.rectangle([6, 20, CANVAS - 6, CANVAS - 20], fill=bg + (255,), outline=fg + (255,), width=2)
        words = ["School Zone", "Mon-Fri", "END", "7.5T", "Except buses", "Term time", "8-9am", "Slow"]
        _number(
            d, rng, words[rng.integers(len(words))], (CANVAS / 2, CANVAS / 2), int(rng.uniform(12, 18)), fg
        )
    elif kind == 1:  # blue square information sign with a letter
        d.rectangle(
            [8, 8, CANVAS - 8, CANVAS - 8], fill=(20, 70, 170, 255), outline=(245, 245, 245, 255), width=3
        )
        _number(d, rng, "PHi"[rng.integers(3)], (CANVAS / 2, CANVAS / 2), 48, (245, 245, 245))
    elif kind == 2:  # countdown-marker bars without roundel
        d.rectangle([24, 4, CANVAS - 24, CANVAS - 4], fill=(245, 245, 245, 255))
        for i in range(int(rng.integers(1, 4))):
            y = 20 + i * 22
            d.polygon(
                [(28, y + 10), (CANVAS - 28, y - 4), (CANVAS - 28, y + 6), (28, y + 20)],
                fill=(15, 15, 15, 255),
            )
    elif kind == 3:  # green ring with a non-speed symbol or text
        d.ellipse([6, 6, CANVAS - 6, CANVAS - 6], fill=(0, 140, 110, 255))
        d.ellipse([18, 18, CANVAS - 18, CANVAS - 18], fill=(245, 245, 245, 255))
        _number(d, rng, ["20's", "Kids", "Slow"][rng.integers(3)], (CANVAS / 2, CANVAS / 2), 18, (15, 15, 15))
    # kind == 4: nothing, background only
    return img


def background(rng) -> np.ndarray:
    kind = rng.integers(4)
    if kind == 0:  # sky
        top, bot = _jitter(rng, (140, 180, 230), 30), _jitter(rng, (200, 220, 240), 20)
    elif kind == 1:  # foliage
        top, bot = _jitter(rng, (60, 100, 50), 30), _jitter(rng, (90, 120, 60), 30)
    elif kind == 2:  # buildings / road
        top, bot = _jitter(rng, (120, 110, 100), 40), _jitter(rng, (90, 90, 95), 30)
    else:  # dusk / night
        top, bot = _jitter(rng, (30, 35, 50), 20), _jitter(rng, (60, 55, 50), 20)
    t = np.linspace(0, 1, CANVAS)[:, None, None]
    img = (1 - t) * np.array(top) + t * np.array(bot)
    img = np.repeat(img, CANVAS, axis=1)
    noise = cv2.GaussianBlur(rng.normal(0, 25, (CANVAS, CANVAS, 3)), (0, 0), rng.uniform(1, 4))
    return np.clip(img + noise, 0, 255).astype(np.float32)


def compose(rng, sign: Image.Image) -> np.ndarray:
    """Place a sign on a background with perspective, lighting and sensor effects; return 32x32 RGB."""
    s = np.array(sign).astype(np.float32)
    # Perspective / scale / rotation, keeping the sign at 70-95 % of the crop like GTSRB.
    scale = rng.uniform(0.7, 0.95)
    c = CANVAS / 2
    src = np.float32([[0, 0], [CANVAS, 0], [CANVAS, CANVAS], [0, CANVAS]])
    half = CANVAS * scale / 2
    dst = np.float32([[c - half, c - half], [c + half, c - half], [c + half, c + half], [c - half, c + half]])
    dst += rng.uniform(-0.08, 0.08, dst.shape).astype(np.float32) * CANVAS * scale
    dst += np.float32(rng.uniform(-6, 6, 2))
    m = cv2.getPerspectiveTransform(src, dst)
    s = cv2.warpPerspective(s, m, (CANVAS, CANVAS), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    alpha = s[..., 3:4] / 255.0
    img = background(rng) * (1 - alpha) + s[..., :3] * alpha
    # Lighting: global gain, colour cast, optional glare spot.
    img = img * rng.uniform(0.35, 1.3) + rng.uniform(-15, 15, 3)
    if rng.random() < 0.2:
        yy, xx = np.mgrid[:CANVAS, :CANVAS]
        cy, cx = rng.uniform(0, CANVAS, 2)
        img += 120 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rng.uniform(8, 25) ** 2))[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4)) * 2 + 1
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.3:  # motion blur
        k = int(rng.integers(3, 8))
        kern = np.zeros((k, k), np.float32)
        kern[k // 2] = 1 / k
        img = cv2.filter2D(img, -1, kern)
    img = cv2.resize(img, (OUT, OUT), interpolation=cv2.INTER_AREA)
    img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(0, 6), img.shape), 0, 255).astype(
        np.uint8
    )
    if rng.random() < 0.3:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    return img


# (label, weight, drawer). Weights are relative to --per-class.
Recipe = tuple[int, float, Callable[[np.random.Generator], Image.Image]]
RECIPES: list[Recipe] = [
    *[(R.VALUE_TO_CLASS[v], 0.4, lambda g, v=v: roundel(g, v)) for v in (20, 30, 50, 60, 70)],
    (R.SPEED_40, 1.0, lambda g: roundel(g, 40)),
    *[(R.VALUE_TO_CLASS[v], 0.3, lambda g, v=v: led_roundel(g, v, lit=True)) for v in (20, 30)],
    (R.ADVISORY, 1.0, lambda g: roundel(g, int(g.choice([20, 20, 20, 30])), ring_rgb=(0, 140, 110))),
    (R.LED_INACTIVE, 1.0, lambda g: led_roundel(g, int(g.choice([20, 20, 30])), lit=False)),
    (R.NATIONAL_LIMIT_CLASS, 0.5, national_limit),
    (R.ROADWORKS_DIAMOND, 1.0, roadworks_diamond),
    (R.OTHER, 2.0, other_sign),
]


def generate(per_class: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for label, weight, draw in RECIPES:
        for _ in range(int(per_class * weight)):
            xs.append(compose(rng, draw(rng)))
            ys.append(label)
    return np.stack(xs), np.array(ys, np.int64)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/synth.npz")
    p.add_argument("--per-class", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    x, y = generate(a.per_class, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, features=x, labels=y)
    print(f"{len(x)} images, fonts used: {len(FONTS.paths) or 'Pillow default'}; counts:", np.bincount(y))


if __name__ == "__main__":
    main()
