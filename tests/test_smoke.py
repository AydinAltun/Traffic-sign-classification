"""Fast checks that run without the dataset."""

import pickle

import numpy as np
import pytest

from tsr import data
from tsr.model import build_model
from tsr.train import class_weights


def test_class_names():
    names = data.load_class_names()
    assert len(names) == data.NUM_CLASSES
    assert names[14] == "Stop"


def test_preprocess_shape_range_and_resize():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    out = data.preprocess_image(img)
    assert out.shape == (32, 32, 1) and out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0
    big = rng.integers(0, 256, size=(240, 240, 3), dtype=np.uint8)
    assert data.preprocess_image(big).shape == (32, 32, 1)
    assert data.preprocess_batch(np.stack([img, img])).shape == (2, 32, 32, 1)


def test_load_split_validates(tmp_path):
    x = np.zeros((5, 32, 32, 3), np.uint8)
    with open(tmp_path / "train.p", "wb") as f:
        pickle.dump({"features": x, "labels": np.arange(5)}, f)
    xs, ys = data.load_split(tmp_path, "train")
    assert xs.shape == (5, 32, 32, 3) and ys.tolist() == [0, 1, 2, 3, 4]
    with open(tmp_path / "valid.p", "wb") as f:
        pickle.dump({"features": x, "labels": np.arange(4)}, f)
    with pytest.raises(ValueError):
        data.load_split(tmp_path, "valid")


def test_class_weights_inverse_frequency():
    w = class_weights(np.array([0, 0, 0, 1]), num_classes=2)
    assert w[1] > w[0]


def test_model_trains_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.random((16, 32, 32, 1), dtype=np.float32)
    y = rng.integers(0, data.NUM_CLASSES, 16)
    model = build_model()
    model.fit(x, y, epochs=1, batch_size=8, verbose=0)
    path = tmp_path / "m.keras"
    model.save(path)

    import keras

    reloaded = keras.models.load_model(path)
    p1, p2 = model.predict(x, verbose=0), reloaded.predict(x, verbose=0)
    assert p1.shape == (16, data.NUM_CLASSES)
    np.testing.assert_allclose(p1.sum(axis=1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(p1, p2, rtol=1e-5, atol=1e-6)


def test_corruptions_keep_shape_and_dtype():
    from tsr.robustness import CORRUPTIONS, SEVERITIES, corrupt

    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(3, 32, 32, 3), dtype=np.uint8)
    for name in CORRUPTIONS:
        for s in SEVERITIES:
            out = corrupt(x, name, s)
            assert out.shape == x.shape and out.dtype == np.uint8, name


def test_calibration_metrics():
    from tsr.evaluate import expected_calibration_error, risk_coverage

    conf = np.array([0.99, 0.99, 0.6, 0.6])
    correct = np.array([True, True, True, False])
    assert expected_calibration_error(conf, correct) < 0.1
    rc = {r["threshold"]: r for r in risk_coverage(conf, correct)}
    assert rc[0.5]["false_accept_rate"] == 0.25 and rc[0.9]["false_accept_rate"] == 0.0


def test_tflite_int8_export_matches_keras():
    from tsr.export import TFLiteClassifier, _inference_model, convert

    rng = np.random.default_rng(0)
    x = rng.random((8, 32, 32, 1), dtype=np.float32)
    model = _inference_model(build_model())
    assert "augmentation" not in [layer.name for layer in model.layers]
    ref = model.predict(x, verbose=0)
    fp32 = TFLiteClassifier(convert(model, "fp32"))
    np.testing.assert_allclose(fp32.predict_one(x[0]), ref[0], atol=1e-4)
    int8 = TFLiteClassifier(convert(model, "int8", x))
    assert int8.predict_one(x[0]).shape == (43,)
