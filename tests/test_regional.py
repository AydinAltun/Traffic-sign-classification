"""Decision-layer and rendering tests for the regional edge cases (no model needed)."""

import numpy as np
import pytest

from tsr import signs
from tsr.isa import Observation, Plate, SignKind, Vehicle, decide
from tsr.scenarios import SCENARIOS, check_decision


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_scenario_decision(scenario):
    assert check_decision(scenario)["pass"], scenario.description


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_scenario_renders(scenario):
    img = scenario.render()
    assert img.shape == (signs.SIZE, signs.SIZE, 3) and img.dtype == np.uint8


def test_advisory_sign_never_sets_a_limit():
    for region in ("GB", "IM", "IE", "DE"):
        assert decide(Observation(SignKind.ADVISORY_SPEED, 20), region, "urban").action == "ignore"


def test_vehicle_class_plate_applies_to_matching_vehicle():
    obs = Observation(SignKind.SPEED_LIMIT, 40, Plate.VEHICLE_CLASS, plate_vehicle="hgv>7.5t")
    assert decide(obs, "GB", "single", Vehicle("car")).action == "ignore"
    hgv = decide(obs, "GB", "single", Vehicle("hgv>7.5t"))
    assert (hgv.action, hgv.limit) == ("adopt", 40)


def test_national_limit_depends_on_region():
    obs = Observation(SignKind.NATIONAL_LIMIT)
    assert decide(obs, "GB", "dual").limit == 70
    im = decide(obs, "IM", "dual")
    assert im.action == "adopt" and im.limit is None
    assert decide(obs, "GB", "unknown_road").action == "no_change"


def test_units_follow_region():
    obs = Observation(SignKind.SPEED_LIMIT, 50)
    assert decide(obs, "GB", "urban").unit == "mph"
    assert decide(obs, "IE", "urban").unit == "km/h"


def test_ring_colour_separates_regulatory_from_advisory_and_unlit():
    assert signs.ring_colour(signs.speed_roundel(30)) == "red"
    assert signs.ring_colour(signs.speed_roundel(20, ring=signs.GREEN)) == "green"
    assert signs.ring_colour(signs.led_school_roundel(lit=True)) == "red"
    assert signs.ring_colour(signs.led_school_roundel(lit=False)) == "none"
    for v in signs.vary(signs.speed_roundel(20, ring=signs.GREEN), 10):
        assert signs.ring_colour(v) == "green"
