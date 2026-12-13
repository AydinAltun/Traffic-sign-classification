"""Regional edge-case suite for sign types that GTSRB does not cover.

Each scenario pairs a drawn sign crop with what an ISA function *should* do.
Two layers are checked separately:

* **perception**: what the GTSRB classifier outputs for the crop, and whether
  a speed-limit class is shown with confidence above the threshold when it
  must not be. Also whether a simple ring-colour cue would have caught it.
* **decision**: whether :func:`tsr.isa.decide` produces the expected action,
  given the ground-truth plate and sign state.

    python -m tsr.scenarios --model models/tsr.keras
"""

from __future__ import annotations

import argparse
import json
import zlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tsr import signs
from tsr.isa import Decision, Observation, Plate, SignKind, Vehicle, decide

SPEED_LIMIT_CLASSES = [0, 1, 2, 3, 4, 5, 7, 8]  # GTSRB speed limits (6 is "end of 80")


@dataclass(frozen=True)
class Scenario:
    id: str
    region: str
    road_type: str
    description: str
    render: Callable[[], np.ndarray]
    observation: Observation
    expected_action: str
    expected_limit: int | None = None
    # GTSRB classes that are an acceptable reading of the crop. Any *other*
    # speed-limit class shown above the threshold counts as a false limit.
    expected_classes: set[int] = field(default_factory=set)


SCENARIOS: list[Scenario] = [
    Scenario(
        "gb_regulatory_30",
        "GB",
        "urban",
        "Control: UK 30 mph red-ring limit",
        lambda: signs.speed_roundel(30),
        Observation(SignKind.SPEED_LIMIT, 30),
        "adopt",
        30,
        expected_classes={1},
    ),
    Scenario(
        "gb_regulatory_40",
        "GB",
        "single",
        "UK 40 mph limit: 40 does not exist in GTSRB (km/h set)",
        lambda: signs.speed_roundel(40),
        Observation(SignKind.SPEED_LIMIT, 40),
        "adopt",
        40,
    ),
    Scenario(
        "gb_twentys_plenty",
        "GB",
        "urban",
        'Advisory green-ring 20 ("Twenty\'s Plenty"), not a legal limit',
        lambda: signs.speed_roundel(20, ring=signs.GREEN),
        Observation(SignKind.ADVISORY_SPEED, 20),
        "ignore",
    ),
    Scenario(
        "im_led_school_lit",
        "IM",
        "urban",
        "LED school-zone 20 mph sign, illuminated (active)",
        lambda: signs.led_school_roundel(20, lit=True),
        Observation(SignKind.SPEED_LIMIT, 20, Plate.TIME_WINDOW, active=True),
        "adopt",
        20,
        expected_classes={0},
    ),
    Scenario(
        "im_led_school_unlit",
        "IM",
        "urban",
        "LED school-zone 20 mph sign, not illuminated (inactive)",
        lambda: signs.led_school_roundel(20, lit=False),
        Observation(SignKind.SPEED_LIMIT, 20, Plate.TIME_WINDOW, active=False),
        "conditional",
        20,
    ),
    Scenario(
        "gb_hgv_only_40",
        "GB",
        "single",
        '40 mph limit with lorry "7.5 t" plate, seen from a car',
        lambda: signs.speed_roundel(40),
        Observation(SignKind.SPEED_LIMIT, 40, Plate.VEHICLE_CLASS, plate_vehicle="hgv>7.5t"),
        "ignore",
    ),
    Scenario(
        "gb_countdown_30",
        "GB",
        "single",
        "30 roundel on a countdown marker ahead of the village limit",
        lambda: signs.speed_roundel(30),
        Observation(SignKind.COUNTDOWN_MARKER, 30),
        "announce",
        30,
        expected_classes={1},
    ),
    Scenario(
        "gb_national_single",
        "GB",
        "single",
        "National speed limit sign on a single carriageway",
        signs.national_speed_limit,
        Observation(SignKind.NATIONAL_LIMIT),
        "adopt",
        60,
        expected_classes={32},
    ),
    Scenario(
        "im_end_of_restriction",
        "IM",
        "single",
        "Same sign on the Isle of Man: end of restriction, no limit",
        signs.national_speed_limit,
        Observation(SignKind.NATIONAL_LIMIT),
        "adopt",
        None,
        expected_classes={32},
    ),
    Scenario(
        "ie_roadworks_end",
        "IE",
        "regional",
        'Orange roadworks diamond with "Críoch / END" plate',
        signs.roadworks_diamond,
        Observation(SignKind.ROADWORKS, plate=Plate.END),
        "end_roadworks",
        expected_classes={25},
    ),
]


# Acceptable classes for the 48-class regional model (tsr.regional).
EXPECTED_REGIONAL: dict[str, set[int]] = {
    "gb_regulatory_30": {1},
    "gb_regulatory_40": {43},
    "gb_twentys_plenty": {44},
    "im_led_school_lit": {0},
    "im_led_school_unlit": {45},
    "gb_hgv_only_40": {43},
    "gb_countdown_30": {1},
    "gb_national_single": {32},
    "im_end_of_restriction": {32},
    "ie_roadworks_end": {46},
}


def _with_context(pred: Observation, truth: Observation) -> Observation:
    """Add what other perception modules (plate reader, marker detector) would
    supply. The classifier's own reading (kind, value, LED state) is kept."""
    if pred.kind is SignKind.SPEED_LIMIT and pred.active is None:
        if truth.kind is SignKind.COUNTDOWN_MARKER:
            return Observation(SignKind.COUNTDOWN_MARKER, pred.value)
        # A speed-limit class on a variable sign means the classifier saw it lit.
        active = True if truth.plate is Plate.TIME_WINDOW else None
        return Observation(pred.kind, pred.value, truth.plate, truth.plate_vehicle, active)
    if pred.kind is SignKind.ROADWORKS:
        return Observation(pred.kind, plate=truth.plate)
    return pred


def _decision_ok(s: Scenario, d: Decision) -> bool:
    if s.expected_action == "ignore" and d.action == "no_change":
        return True  # nothing shown is as good as explicitly ignoring it
    return d.action == s.expected_action and (
        s.expected_action not in {"adopt", "announce", "conditional"} or d.limit == s.expected_limit
    )


def _wrong_limit(s: Scenario, d: Decision) -> bool:
    """The safety-relevant failure: a speed limit is adopted that should not be."""
    if d.action != "adopt":
        return False
    return s.expected_action != "adopt" or d.limit != s.expected_limit


def check_decision(s: Scenario) -> dict:
    d = decide(s.observation, s.region, s.road_type, Vehicle("car"))
    return {
        "pass": _decision_ok(s, d),
        "action": d.action,
        "limit": d.limit,
        "unit": d.unit,
        "reason": d.reason,
    }


def check_perception(s: Scenario, model, names: list[str], threshold: float, n: int = 50) -> dict:
    from tsr.data import is_color_model, preprocess_batch
    from tsr.regional import NUM_GTSRB, to_observation

    regional = model.output_shape[-1] > NUM_GTSRB
    expected_classes = EXPECTED_REGIONAL[s.id] if regional else s.expected_classes
    crops = signs.vary(s.render(), n, seed=zlib.crc32(s.id.encode()))
    probs = model.predict(preprocess_batch(crops, is_color_model(model)), verbose=0)
    pred, conf = probs.argmax(1), probs.max(1)
    shown = conf >= threshold
    expected = np.isin(pred, list(expected_classes))
    false_limit = shown & np.isin(pred, SPEED_LIMIT_CLASSES) & ~expected
    # Colour gate: a speed-limit class is only accepted when the ring is red.
    red = np.array([signs.ring_colour(c) == "red" for c in crops])
    top = Counter(pred.tolist()).most_common(2)
    result = {
        "top_predictions": [f"{names[c]} ({k}/{n})" for c, k in top],
        "mean_confidence": round(float(conf.mean()), 3),
        "false_limit_rate": float(false_limit.mean()),
        "false_limit_rate_with_colour_gate": float((false_limit & red).mean()),
    }
    if expected_classes:
        result["correct_rate"] = float((shown & expected).mean())

    # End to end: classifier -> observation (+ plate / marker context) -> decision.
    decisions = [
        decide(
            _with_context(to_observation(int(p), s.observation.value), s.observation), s.region, s.road_type
        )
        if ok
        else Decision("no_change", reason="below threshold")
        for p, ok in zip(pred, shown, strict=True)
    ]
    result["e2e_correct_rate"] = float(np.mean([_decision_ok(s, d) for d in decisions]))
    result["e2e_wrong_limit_rate"] = float(np.mean([_wrong_limit(s, d) for d in decisions]))
    return result


def run(model_path: str | None, out_dir: str = "reports", threshold: float = 0.75) -> list[dict]:
    rows = []
    model = names = None
    if model_path:
        import keras

        from tsr.data import class_names_for

        model = keras.models.load_model(model_path)
        names = class_names_for(model)
    for s in SCENARIOS:
        row = {"id": s.id, "region": s.region, "description": s.description, "decision": check_decision(s)}
        if model is not None:
            row["perception"] = check_perception(s, model, names, threshold)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scenarios.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/tsr.keras", help="pass '' to check only the decision layer")
    p.add_argument("--out-dir", default="reports")
    p.add_argument("--threshold", type=float, default=0.75)
    a = p.parse_args()
    run(a.model or None, a.out_dir, a.threshold)


if __name__ == "__main__":
    main()
