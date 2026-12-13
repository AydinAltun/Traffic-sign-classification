"""Robustness of the classifier to adverse conditions.

GTSRB test images are mostly clear, daytime crops. A production TSR function
also has to cope with night, glare, rain/fog, motion blur, sensor noise, dirt
and partial occlusion. This script applies synthetic corruptions (in the spirit
of ImageNet-C) to the raw RGB test images *before* the normal preprocessing and
reports accuracy, macro-F1 and the false-accept rate at the confidence
threshold used by the demo.

    python -m tsr.robustness --model models/tsr.keras --data-dir data

Synthetic corruptions are a cheap screening tool, not a substitute for real
recorded data covering the operational design domain.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import cv2
import keras
import numpy as np
from sklearn.metrics import f1_score

from tsr.data import is_color_model, load_split, preprocess_batch

Corruption = Callable[[np.ndarray, int, np.random.Generator], np.ndarray]


def _clip(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 255).astype(np.uint8)


def darken(img, s, rng):  # night / underexposure
    return _clip(img.astype(np.float32) * (1.0 - 0.17 * s))


def overexpose(img, s, rng):  # low sun, glare
    return _clip(img.astype(np.float32) * (1.0 + 0.3 * s) + 20 * s)


def fog(img, s, rng):  # contrast loss towards grey haze
    a = 0.15 * s
    return _clip(img.astype(np.float32) * (1 - a) + 200 * a)


def gaussian_noise(img, s, rng):  # sensor noise in low light
    return _clip(img.astype(np.float32) + rng.normal(0, 6 * s, img.shape))


def motion_blur(img, s, rng):  # ego motion, rolling shutter
    k = 1 + 2 * s
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def defocus_blur(img, s, rng):  # dirty / wet windscreen, out of focus
    k = 1 + 2 * ((s + 1) // 2)
    return cv2.GaussianBlur(img, (k, k), 0.4 * s)


def occlusion(img, s, rng):  # foliage, snow, stickers: a random grey patch
    out = img.copy()
    side = int(img.shape[0] * (0.1 + 0.08 * s))
    y, x = rng.integers(0, img.shape[0] - side + 1, 2)
    out[y : y + side, x : x + side] = 128
    return out


def jpeg(img, s, rng):  # compression artefacts on the video link
    q = max(5, 60 - 11 * s)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


CORRUPTIONS: dict[str, Corruption] = {
    "darken": darken,
    "overexpose": overexpose,
    "fog": fog,
    "gaussian_noise": gaussian_noise,
    "motion_blur": motion_blur,
    "defocus_blur": defocus_blur,
    "occlusion": occlusion,
    "jpeg": jpeg,
}
SEVERITIES = (1, 3, 5)


def corrupt(images: np.ndarray, name: str, severity: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fn = CORRUPTIONS[name]
    return np.stack([fn(img, severity, rng) for img in images])


def _score(model, x_rgb, y, threshold):
    probs = model.predict(preprocess_batch(x_rgb, is_color_model(model)), batch_size=512, verbose=0)
    pred, conf = probs.argmax(1), probs.max(1)
    accepted = conf >= threshold
    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "coverage": float(accepted.mean()),
        # Share of all images where the system would display a *wrong* sign.
        "false_accept_rate": float((accepted & (pred != y)).mean()),
    }


def run(model_path, data_dir, out_dir="reports", threshold=0.75, limit=None) -> dict:
    model = keras.models.load_model(model_path)
    x, y = load_split(data_dir, "test")
    if limit:
        x, y = x[:limit], y[:limit]
    results = {"clean": _score(model, x, y, threshold)}
    print(f"{'clean':<22} {results['clean']}")
    for name in CORRUPTIONS:
        for s in SEVERITIES:
            key = f"{name}@{s}"
            results[key] = _score(model, corrupt(x, name, s), y, threshold)
            print(f"{key:<22} {results[key]}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "robustness.json").write_text(json.dumps({"threshold": threshold, "results": results}, indent=2))
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/tsr.keras")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="reports")
    p.add_argument("--threshold", type=float, default=0.75)
    p.add_argument("--limit", type=int, help="only use the first N test images (quick runs)")
    a = p.parse_args()
    run(a.model, a.data_dir, a.out_dir, a.threshold, a.limit)


if __name__ == "__main__":
    main()
