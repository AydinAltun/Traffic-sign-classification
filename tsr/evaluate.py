"""Evaluate a trained model on the held-out test split.

python -m tsr.evaluate --model models/tsr.keras --data-dir data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from tsr.data import class_names_for, is_color_model, load_split, preprocess_batch


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Gap between confidence and actual accuracy, averaged over confidence bins.

    A TSR function that gates its output on a confidence threshold relies on the
    score meaning what it says; a large ECE means the threshold is unreliable.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def risk_coverage(conf: np.ndarray, correct: np.ndarray, thresholds=(0.5, 0.75, 0.9, 0.95, 0.99)) -> list:
    """For each threshold: share of signs shown (coverage), accuracy of those shown,
    and share of all images where a wrong sign would be shown (false accepts)."""
    rows = []
    for t in thresholds:
        acc_mask = conf >= t
        rows.append(
            {
                "threshold": t,
                "coverage": float(acc_mask.mean()),
                "selective_accuracy": float(correct[acc_mask].mean()) if acc_mask.any() else None,
                "false_accept_rate": float((acc_mask & ~correct).mean()),
            }
        )
    return rows


def evaluate(
    model_path: str | Path,
    data_dir: str | Path,
    out_dir: str | Path = "reports",
    synth_test: str | Path | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(model_path)
    names = class_names_for(model)

    x_test, y_test = load_split(data_dir, "test")
    if synth_test:
        xs, ys = np.load(synth_test)["features"], np.load(synth_test)["labels"]
        x_test, y_test = np.concatenate([x_test, xs]), np.concatenate([y_test, ys])
    probs = model.predict(preprocess_batch(x_test, is_color_model(model)), batch_size=256, verbose=0)
    y_pred = probs.argmax(axis=1)

    labels = list(range(len(names)))
    acc = float((y_pred == y_test).mean())
    report = classification_report(
        y_test, y_pred, labels=labels, target_names=names, digits=4, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    # Most frequent mistakes, useful for spotting look-alike signs.
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:10], off.shape))[0]
    confusions = [
        {"true": names[t], "predicted": names[p], "count": int(off[t, p])} for t, p in top if off[t, p]
    ]

    conf, correct = probs.max(axis=1), y_pred == y_test
    summary = {
        "test_accuracy": acc,
        "expected_calibration_error": expected_calibration_error(conf, correct),
        "risk_coverage": risk_coverage(conf, correct),
        # Macro over the classes present in the test data (the regional model has extra classes).
        "macro_f1": float(np.mean([report[names[c]]["f1-score"] for c in np.unique(y_test)])),
        "predicted_as_regional_class": int((y_pred >= 43).sum()) if len(names) > 43 else 0,
        "worst_classes_by_f1": sorted(
            ({"class": n, "f1": report[n]["f1-score"]} for n in names if report[n]["support"]),
            key=lambda r: r["f1"],
        )[:5],
        "top_confusions": confusions,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    print(classification_report(y_test, y_pred, labels=labels, target_names=names, digits=4, zero_division=0))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/tsr.keras")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="reports")
    p.add_argument("--synth-test", help="also evaluate on a synthetic .npz from tsr.synth (regional model)")
    a = p.parse_args()
    evaluate(a.model, a.data_dir, a.out_dir, a.synth_test)


if __name__ == "__main__":
    main()
