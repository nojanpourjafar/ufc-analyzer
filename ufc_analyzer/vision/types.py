"""Shared records passed between the video stages.

Fighters are always slots 0 and 1. Names are attached for display only and never reach a model.
Market prices have no place in these records: they are shown beside the forecasts, never used by them.
"""

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

Position = Literal["standing", "clinch", "ground", "unknown"]
Status = Literal["tracked", "lost"]


@dataclass(frozen=True)
class Frame:
    t: float  # seconds from the start of the source
    image: np.ndarray  # BGR, height x width x 3
    round: int | None = None
    clock: float | None = None  # active seconds elapsed in the round, when known


@dataclass(frozen=True)
class Body:
    status: Status
    box: tuple[float, float, float, float] | None  # x, y, width, height in pixels
    joints: np.ndarray | None  # 17 x 3, COCO order: x, y, confidence
    confidence: float


@dataclass(frozen=True)
class Tracks:
    t: float
    bodies: tuple[Body, Body]
    cut: bool  # the camera changed since the previous frame


@dataclass(frozen=True)
class Perception:
    t: float
    position: Position
    position_confidence: float
    top: Literal[0, 1] | None  # who is on top, on the ground only
    actions: tuple[dict[str, float], dict[str, float]]  # label -> probability, per fighter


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
