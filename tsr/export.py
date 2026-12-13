"""Export for embedded inference and measure latency.

    python -m tsr.export --model models/tsr.keras --data-dir data

Writes three TFLite variants to ``models/``:

* ``tsr_fp32.tflite``  reference
* ``tsr_fp16.tflite``  float16 weights (GPU delegates)
* ``tsr_int8.tflite``  full-integer, int8 in/out (NPUs, DSPs, microcontrollers),
  calibrated on a sample of training images

and reports size, single-image CPU latency and test accuracy of each, so the
accuracy cost of quantisation is visible. Latency is measured on the host
machine and only indicates relative cost; measure on the target ECU/SoC.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from tsr.data import is_color_model, load_split, preprocess_batch

try:  # LiteRT is the successor of tf.lite.Interpreter, which is being removed from TensorFlow.
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # pragma: no cover
    Interpreter = tf.lite.Interpreter


def _inference_model(model: keras.Model) -> keras.Model:
    """Drop the training-only augmentation block so it is not exported."""
    if "augmentation" not in [layer.name for layer in model.layers]:
        return model
    inputs = keras.Input(shape=model.input_shape[1:], name="image")
    x = inputs
    for layer in model.layers[1:]:
        if layer.name != "augmentation":
            x = layer(x)
    return keras.Model(inputs, x, name=model.name + "_infer")


def convert(model: keras.Model, mode: str, rep_data: np.ndarray | None = None) -> bytes:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if mode == "fp16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    elif mode == "int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([s[np.newaxis]] for s in rep_data)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


class TFLiteClassifier:
    def __init__(self, model_content: bytes):
        self.interp = Interpreter(model_content=model_content, num_threads=1)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]

    def predict_one(self, x: np.ndarray) -> np.ndarray:
        if self.inp["dtype"] == np.int8:
            scale, zero = self.inp["quantization"]
            x = np.round(x / scale + zero).clip(-128, 127).astype(np.int8)
        self.interp.set_tensor(self.inp["index"], x[np.newaxis].astype(self.inp["dtype"]))
        self.interp.invoke()
        y = self.interp.get_tensor(self.out["index"])[0]
        if self.out["dtype"] == np.int8:
            scale, zero = self.out["quantization"]
            y = (y.astype(np.float32) - zero) * scale
        return y


def benchmark(clf: TFLiteClassifier, x: np.ndarray, y: np.ndarray, n_latency: int = 500) -> dict:
    for i in range(20):  # warm up
        clf.predict_one(x[i])
    t0 = time.perf_counter()
    for i in range(n_latency):
        clf.predict_one(x[i % len(x)])
    latency_ms = (time.perf_counter() - t0) / n_latency * 1000
    preds = np.array([clf.predict_one(s).argmax() for s in x])
    return {"latency_ms_1thread": round(latency_ms, 3), "accuracy": float((preds == y).mean())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/tsr.keras")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="models")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--calib-samples", type=int, default=500)
    a = p.parse_args()

    model = _inference_model(keras.models.load_model(a.model))
    color = is_color_model(model)
    x_train, _ = load_split(a.data_dir, "train")
    rng = np.random.default_rng(0)
    rep = preprocess_batch(x_train[rng.choice(len(x_train), a.calib_samples, replace=False)], color)
    x_test, y_test = load_split(a.data_dir, "test")
    x_test = preprocess_batch(x_test, color)

    out, report = Path(a.out_dir), {}
    out.mkdir(parents=True, exist_ok=True)
    for mode in ("fp32", "fp16", "int8"):
        blob = convert(model, mode, rep)
        path = out / f"tsr_{mode}.tflite"
        path.write_bytes(blob)
        stats = benchmark(TFLiteClassifier(blob), x_test, y_test)
        report[mode] = {"size_kb": round(len(blob) / 1024, 1), **stats}
        print(mode, report[mode])
    Path(a.report_dir).mkdir(parents=True, exist_ok=True)
    (Path(a.report_dir) / "export.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
