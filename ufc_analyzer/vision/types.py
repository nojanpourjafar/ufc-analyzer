"""Shared records passed between the video stages.

Fighters are always slots 0 and 1. Names are attached for display only and never reach a model.
Market prices have no place in these records: they are shown beside the forecasts, never used by them.
"""

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

# "standing" means apart. "back" is back control, standing or on the mat.
Position = Literal["standing", "clinch", "ground", "back", "scramble", "unknown"]
Slot = Literal[0, 1]
Status = Literal["tracked", "lost"]


@dataclass(frozen=True)
class Frame:
    t: float  # seconds from the start of the source
    image: np.ndarray  # BGR, height x width x 3
    round: int | None = None
    clock: float | None = None  # seconds ELAPSED in the round (not left; see Bug.elapsed), when known


@dataclass(frozen=True)
class Body:
    status: Status
    box: tuple[float, float, float, float] | None  # x, y, width, height in pixels
    joints: np.ndarray | None  # 17 x 3, COCO order: x, y, confidence
    confidence: float


@dataclass(frozen=True)
class ContactRegion:
    """Both fighters tangled together: one region instead of two guessed skeletons."""

    box: tuple[float, float, float, float]  # x, y, width, height in pixels, union of both fighters
    since: float  # t when contact began; a camera cut ends it
    members: Literal[0, 1, 2]  # bodies the detector saw inside (0 = region carried from before)
    identity: tuple[Slot, Slot] | None  # slot owning each shorts signature, None when unsure
    shown: tuple[float, float] = (0.0, 0.0)  # how strongly each fighter's shorts show here, offline only


@dataclass(frozen=True)
class Tracks:
    t: float
    bodies: tuple[Body, Body]  # both "lost" while contact is set
    cut: bool  # the camera changed since the previous frame
    contact: ContactRegion | None = None


@dataclass(frozen=True)
class Perception:
    t: float
    position: Position
    position_confidence: float
    top: Slot | None  # fighter in control (on top, or taking the back); None if none, unclear or lost
    actions: tuple[dict[str, float], dict[str, float]]  # label -> probability, per fighter
    contact: ContactRegion | None = None
    position_probs: dict[str, float] | None = None  # position -> probability, sums to 1
    control_probs: tuple[float, float, float] | None = None  # slot 0, slot 1, nobody
    position_trained: bool = False  # False while position comes from a placeholder
    actions_trained: bool = False
    model_version: str | None = None


@dataclass(frozen=True)
class Danger:
    t: float
    horizon: float  # seconds ahead that the probabilities cover
    submission_possible: tuple[float, float] | None  # position allows one, per attacking fighter
    submission_attempt: tuple[float, float] | None
    finish: tuple[float, float] | None


@dataclass(frozen=True)
class FightState:
    t: float
    win: tuple[float, float]  # sums to 1
    momentum: float | None  # win[0] now minus win[0] 60 active seconds ago
    trained: bool  # False while any input comes from an untrained placeholder
    reasons: tuple[str, ...]


class Tracker(Protocol):
    def update(self, frame: Frame) -> Tracks: ...


class Perceiver(Protocol):
    def update(self, frame: Frame, tracks: Tracks) -> Perception: ...


class DangerModel(Protocol):
    def update(self, tracks: Tracks, perception: Perception) -> Danger: ...


class StateModel(Protocol):
    def update(self, frame: Frame, perception: Perception, danger: Danger) -> FightState: ...
