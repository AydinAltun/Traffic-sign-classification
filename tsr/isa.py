"""A minimal, region-aware speed-limit decision layer.

The classifier answers "which sign shape is this?". Whether that sign changes
the limit for *this* vehicle *here* depends on supplementary plates, sign state
and regional rules. This module makes those rules explicit and unit-testable.

It is deliberately small: real ISA logic also fuses map data, road type,
temporal tracking and lane assignment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class SignKind(str, Enum):
    SPEED_LIMIT = "speed_limit"  # red-ring regulatory limit
    ADVISORY_SPEED = "advisory_speed"  # e.g. green-ring "Twenty's Plenty", not enforceable
    NATIONAL_LIMIT = "national_limit"  # white disc + black diagonal
    COUNTDOWN_MARKER = "countdown_marker"  # advance distance marker before a limit change
    ROADWORKS = "roadworks"
    OTHER = "other"


class Plate(str, Enum):
    NONE = "none"
    VEHICLE_CLASS = "vehicle_class"  # e.g. lorry pictogram "7.5 t"
    TIME_WINDOW = "time_window"  # e.g. "School Zone 08:20-09:15 Mon-Fri term time"
    END = "end"  # e.g. "END" / "Críoch" under a roadworks sign


@dataclass(frozen=True)
class Region:
    code: str
    unit: str  # "km/h" or "mph"
    # What a national-limit / end-of-restriction sign means, by road type.
    # None means no limit applies.
    national_limit: dict[str, int | None] = field(default_factory=dict)


REGIONS: dict[str, Region] = {
    "DE": Region("DE", "km/h", {"urban": 50, "rural": 100, "motorway": None}),
    "GB": Region("GB", "mph", {"urban": 30, "single": 60, "dual": 70, "motorway": 70}),
    # Isle of Man: the same sign ends the restriction and many roads have no limit.
    "IM": Region("IM", "mph", {"urban": None, "single": None, "dual": None}),
    "IE": Region("IE", "km/h", {"urban": 50, "regional": 80, "national": 100, "motorway": 120}),
}


@dataclass(frozen=True)
class Observation:
    kind: SignKind
    value: int | None = None
    plate: Plate = Plate.NONE
    plate_vehicle: str | None = None  # e.g. "hgv>7.5t"
    active: bool | None = None  # LED / variable sign state, None if not a variable sign


@dataclass(frozen=True)
class Vehicle:
    category: str = "car"  # "car", "hgv>7.5t", ...


@dataclass(frozen=True)
class Decision:
    action: str  # "adopt", "ignore", "conditional", "announce", "end_roadworks", "no_change"
    limit: int | None = None
    unit: str | None = None
    reason: str = ""


def decide(obs: Observation, region: str, road_type: str, vehicle: Vehicle = Vehicle()) -> Decision:
    reg = REGIONS[region]

    if obs.kind is SignKind.ADVISORY_SPEED:
        return Decision("ignore", reason="advisory sign, not a legal limit")

    if obs.kind is SignKind.COUNTDOWN_MARKER:
        return Decision("announce", obs.value, reg.unit, "advance marker: limit starts at the terminal sign")

    if obs.kind is SignKind.ROADWORKS:
        if obs.plate is Plate.END:
            return Decision("end_roadworks", reason="end-of-roadworks plate")
        return Decision("no_change", reason="roadworks warning")

    if obs.kind is SignKind.NATIONAL_LIMIT:
        if road_type not in reg.national_limit:
            return Decision("no_change", reason=f"unknown road type {road_type!r} for {region}")
        limit = reg.national_limit[road_type]
        return Decision(
            "adopt", limit, reg.unit if limit else None, f"national limit in {region} on {road_type}"
        )

    if obs.kind is SignKind.SPEED_LIMIT:
        if obs.plate is Plate.VEHICLE_CLASS and obs.plate_vehicle != vehicle.category:
            return Decision("ignore", reason=f"limit applies to {obs.plate_vehicle} only")
        if obs.active is False:
            return Decision("conditional", obs.value, reg.unit, "variable sign not active")
        if obs.plate is Plate.TIME_WINDOW and obs.active is None:
            return Decision("conditional", obs.value, reg.unit, "time-window plate, state unknown")
        return Decision("adopt", obs.value, reg.unit, "regulatory limit")

    return Decision("no_change", reason="not a speed-relevant sign")
