"""Extended class set for UK / Ireland / Isle of Man signs.

Classes 0-42 are GTSRB. Speed-limit classes are defined by the *number on the
sign*; the unit (km/h or mph) comes from the region in :mod:`tsr.isa`.
Classes 43-47 are new and are trained from synthetic images (:mod:`tsr.synth`).
"""

from __future__ import annotations

from tsr.data import load_class_names
from tsr.isa import Observation, SignKind

NUM_GTSRB = 43
SPEED_40, ADVISORY, LED_INACTIVE, ROADWORKS_DIAMOND, OTHER = range(43, 48)
NUM_REGIONAL = 48

NEW_CLASS_NAMES = {
    SPEED_40: "Speed limit 40",
    ADVISORY: "Advisory speed (green ring)",
    LED_INACTIVE: "LED speed sign, not lit",
    ROADWORKS_DIAMOND: "Roadworks (orange diamond)",
    OTHER: "Other / unknown sign",
}

# Number shown on each speed-limit class.
SPEED_VALUE = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120, SPEED_40: 40}
VALUE_TO_CLASS = {v: c for c, v in SPEED_VALUE.items()}
NATIONAL_LIMIT_CLASS = 32  # GTSRB "end of all limits", same pictogram as the UK national limit sign


def class_names() -> list[str]:
    names = load_class_names()
    names = [f"Speed limit {SPEED_VALUE[i]}" if i in SPEED_VALUE else n for i, n in enumerate(names)]
    names[NATIONAL_LIMIT_CLASS] = "End of all limits / national speed limit"
    return names + [NEW_CLASS_NAMES[c] for c in range(NUM_GTSRB, NUM_REGIONAL)]


def to_observation(cls: int, value_hint: int | None = None) -> Observation:
    """Map a classifier output to what the decision layer needs.

    ``value_hint`` is the number on an advisory or unlit sign, which the class
    alone does not carry (a digit reader would supply it in a real system).
    """
    if cls in SPEED_VALUE:
        return Observation(SignKind.SPEED_LIMIT, SPEED_VALUE[cls])
    if cls == ADVISORY:
        return Observation(SignKind.ADVISORY_SPEED, value_hint)
    if cls == LED_INACTIVE:
        return Observation(SignKind.SPEED_LIMIT, value_hint, active=False)
    if cls == NATIONAL_LIMIT_CLASS:
        return Observation(SignKind.NATIONAL_LIMIT)
    if cls in (ROADWORKS_DIAMOND, 25):
        return Observation(SignKind.ROADWORKS)
    return Observation(SignKind.OTHER)
