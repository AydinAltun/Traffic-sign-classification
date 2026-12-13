"""Train the classifier.

python -m tsr.train --data-dir data --epochs 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import numpy as np

from tsr.data import NUM_CLASSES, load_split, preprocess_batch
from tsr.model import build_model


def class_weights(y: np.ndarray, num_classes: int = NUM_CLASSES) -> dict[int, float]:
    """Inverse-frequency weights; GTSRB is imbalanced (180 to 2010 images per class)."""
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    weights = len(y) / (num_classes * np.maximum(counts, 1))
    return {i: float(w) for i, w in enumerate(weights)}


def train(
    data_dir: str | Path,
    out_dir: str | Path = "models",
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    seed: int = 42,
    balance_classes: bool = False,
) -> keras.Model:
    keras.utils.set_random_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = load_split(data_dir, "train")
    x_val, y_val = load_split(data_dir, "valid")
    x_train, x_val = preprocess_batch(x_train), preprocess_batch(x_val)

    model = build_model(learning_rate=learning_rate)
    model.summary()

    best_path = out_dir / "tsr.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        keras.callbacks.CSVLogger(out_dir / "history.csv"),
    ]
    history = model.fit(
        x_train,
        y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(x_val, y_val),
        shuffle=True,
        callbacks=callbacks,
        class_weight=class_weights(y_train) if balance_classes else None,
    )
    meta = {
        "seed": seed,
        "epochs_run": len(history.history["loss"]),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "balance_classes": balance_classes,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved best model to {best_path}: {meta}")
    return model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="models")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--balance-classes", action="store_true", help="use inverse-frequency class weights")
    a = p.parse_args()
    train(a.data_dir, a.out_dir, a.epochs, a.batch_size, a.lr, a.seed, a.balance_classes)


if __name__ == "__main__":
    main()
