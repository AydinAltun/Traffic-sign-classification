"""Colour preprocessing, synthetic data and the 48-class regional mapping."""

import numpy as np

from tsr import data, regional, synth
from tsr.isa import Observation, Plate, SignKind, decide
from tsr.model import build_model
from tsr.scenarios import SCENARIOS, _with_context


def test_colour_preprocess_keeps_hue():
    red = np.zeros((32, 32, 3), np.uint8)
    red[..., 0] = 200
    green = red[..., ::-1].copy()
    r, g = data.preprocess_image(red, color=True), data.preprocess_image(green, color=True)
    assert r.shape == (32, 32, 3) and r.dtype == np.float32
    assert r[..., 0].mean() > r[..., 2].mean() and g[..., 2].mean() > g[..., 0].mean()
    # The grayscale path makes them indistinguishable in hue, by design of the old model.
    assert data.preprocess_image(red).shape == (32, 32, 1)


def test_regional_class_names():
    names = regional.class_names()
    assert len(names) == regional.NUM_REGIONAL
    assert names[1] == "Speed limit 30" and names[regional.ADVISORY].startswith("Advisory")


def test_synth_generates_every_recipe():
    x, y = synth.generate(per_class=3, seed=0)
    assert x.shape[1:] == (32, 32, 3) and x.dtype == np.uint8
    assert set(np.unique(y)) == {label for label, _, _ in synth.RECIPES}
    assert y.max() < regional.NUM_REGIONAL


def test_to_observation():
    assert regional.to_observation(1) == Observation(SignKind.SPEED_LIMIT, 30)
    assert regional.to_observation(regional.SPEED_40).value == 40
    assert regional.to_observation(regional.ADVISORY, 20).kind is SignKind.ADVISORY_SPEED
    assert regional.to_observation(regional.LED_INACTIVE, 20).active is False
    assert regional.to_observation(32).kind is SignKind.NATIONAL_LIMIT
    assert regional.to_observation(regional.OTHER).kind is SignKind.OTHER


def test_unlit_led_read_as_limit_is_adopted_but_inactive_class_is_not():
    """Reproduces the field failure: if the classifier reads an unlit LED sign as a
    plain 20, the limit is adopted. The dedicated class keeps it conditional."""
    led = next(s for s in SCENARIOS if s.id == "im_led_school_unlit")
    as_limit = _with_context(regional.to_observation(0), led.observation)
    assert decide(as_limit, "IM", "urban").action == "adopt"
    as_inactive = _with_context(regional.to_observation(regional.LED_INACTIVE, 20), led.observation)
    assert decide(as_inactive, "IM", "urban").action == "conditional"


def test_countdown_context():
    obs = _with_context(Observation(SignKind.SPEED_LIMIT, 30), Observation(SignKind.COUNTDOWN_MARKER, 30))
    assert obs.kind is SignKind.COUNTDOWN_MARKER
    road = _with_context(Observation(SignKind.ROADWORKS), Observation(SignKind.ROADWORKS, plate=Plate.END))
    assert decide(road, "IE", "regional").action == "end_roadworks"


def test_regional_colour_model_builds_and_trains():
    model = build_model(num_classes=regional.NUM_REGIONAL, input_shape=(32, 32, 3))
    x, y = synth.generate(per_class=2, seed=1)
    model.fit(data.preprocess_batch(x, color=True), y, epochs=1, batch_size=16, verbose=0)
    assert data.is_color_model(model) and len(data.class_names_for(model)) == regional.NUM_REGIONAL
