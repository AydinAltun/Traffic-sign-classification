"""Dataset loading, download and preprocessing.

The pickled splits (``train.p``, ``valid.p``, ``test.p``) are the 32x32 RGB
version of GTSRB that the original notebook used. Each file is a dict with
``features`` (N, 32, 32, 3) uint8 RGB images and ``labels`` (N,) class ids.
"""

from __future__ import annotations

import argparse
import csv
import pickle
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

DATA_URL = "https://s3-us-west-1.amazonaws.com/udacity-selfdrivingcar/traffic-signs-data.zip"
SPLITS = ("train", "valid", "test")
IMAGE_SIZE = 32
NUM_CLASSES = 43
REPO_ROOT = Path(__file__).resolve().parent.parent
SIGNNAMES_CSV = REPO_ROOT / "signnames.csv"


def download(data_dir: str | Path) -> Path:
    """Download and unpack the pickled GTSRB splits into ``data_dir``."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if all((data_dir / f"{s}.p").exists() for s in SPLITS):
        print(f"Data already present in {data_dir}")
        return data_dir
    archive = data_dir / "traffic-signs-data.zip"
    print(f"Downloading {DATA_URL} ...")
    urllib.request.urlretrieve(DATA_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            # Only extract the expected files, flattened into data_dir.
            base = Path(name).name
            if base in {f"{s}.p" for s in SPLITS}:
                (data_dir / base).write_bytes(zf.read(name))
    archive.unlink()
    return data_dir


def load_split(data_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one split. Only load pickles from a source you trust."""
    path = Path(data_dir) / f"{split}.p"
    with open(path, "rb") as f:
        d = pickle.load(f)
    x, y = np.asarray(d["features"]), np.asarray(d["labels"]).astype(np.int64)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"{path}: {x.shape[0]} images but {y.shape[0]} labels")
    if x.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"{path}: expected images of shape (32, 32, 3), got {x.shape[1:]}")
    return x, y


def load_class_names(path: str | Path = SIGNNAMES_CSV) -> list[str]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["ClassId"]))
    return [r["SignName"] for r in rows]


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def preprocess_image(img_rgb: np.ndarray, color: bool = False) -> np.ndarray:
    """RGB uint8 (H, W, 3) -> float32 (32, 32, C) in [0, 1].

    * ``color=False`` (original model): grayscale + histogram equalisation, C=1.
    * ``color=True`` (regional model): contrast-limited equalisation of the
      lightness channel only, so hue is kept (red vs. green ring, lit vs. unlit
      LEDs), C=3.

    The same function is used for training, evaluation and the webcam demo so
    that the model always sees identically prepared inputs.
    """
    if img_rgb.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        img_rgb = cv2.resize(img_rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    if color:
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
        lab[..., 0] = _CLAHE.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    return (gray.astype(np.float32) / 255.0)[..., np.newaxis]


def preprocess_batch(images_rgb: np.ndarray, color: bool = False) -> np.ndarray:
    return np.stack([preprocess_image(img, color) for img in images_rgb])


def is_color_model(model) -> bool:
    """Colour models take 3 input channels; the original grayscale model takes 1."""
    return model.input_shape[-1] == 3


def class_names_for(model) -> list[str]:
    n = model.output_shape[-1]
    if n == NUM_CLASSES:
        return load_class_names()
    from tsr.regional import class_names

    return class_names()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the GTSRB pickles.")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    out = download(args.data_dir)
    for split in SPLITS:
        x, y = load_split(out, split)
        print(f"{split:>5}: {x.shape[0]:>6} images, {len(np.unique(y))} classes")


if __name__ == "__main__":
    main()
