"""Tracking and inference stages. Only replay supplies saved, gated models."""

import json
from collections import deque
from pathlib import Path

import numpy as np

from scripts.ufc_vision import inside, overlap, transport
from ufc_analyzer.inplay_risk import ROUND

from .types import Body, Danger, FightState, Frame, Perception, Tracks


def validate_boxes(boxes, image):
    h, w = image.shape[:2]
    if boxes.shape != (2, 4) or not all(inside(b, w, h) for b in boxes) or overlap(*boxes) > 0.65:
        raise ValueError("Expected two distinct in-frame boxes at least 8x8")


def scene(image):
    import cv2

    return cv2.resize(image, (32, 18), interpolation=cv2.INTER_AREA)


def changed(before, after):
    import cv2

    return bool(np.mean(cv2.absdiff(before, after).max(axis=2) > 45) > 0.55)


class Tracker:
    def __init__(self, boxes):
        self.boxes = np.array(boxes, dtype=float)
        self.previous = None

    def update(self, frame: Frame) -> Tracks:
        import cv2

        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        current = scene(frame.image)
        cut = False
        if self.previous is None:
            validate_boxes(self.boxes, frame.image)
            scores = (1.0, 1.0)
        elif gray.shape != self.previous.shape:
            raise ValueError("Changing frame size requires a new clip")
        else:
            boxes, scores = zip(
                *(transport(self.previous, gray, b) if b is not None else (None, 0.0) for b in self.boxes)
            )
            cut = changed(self.scene, current)
            if cut:
                boxes = (None, None)
            self.boxes = boxes
            if all(b is not None for b in boxes) and overlap(*boxes) > 0.65:
                self.boxes = (None, None)
        self.scene = current
        self.previous = gray
        bodies = tuple(
            Body("tracked", tuple(box.tolist()), None, score)
            if box is not None
            else Body("lost", None, None, 0.0)
            for box, score in zip(self.boxes, scores)
        )
        return Tracks(frame.t, bodies, cut)


class Perceiver:
    def __init__(self, model=None, history=()):
        self.model = model
        self.history = history

    def update(self, frame: Frame, tracks: Tracks) -> Perception:
        from .contact_features import window_features
        from .position_model import CONTROLS, POSITIONS, Matrix

        if self.model is None:
            return Perception(frame.t, "unknown", 0.0, None, ({}, {}))
        parts = window_features(self.history, frame.t)
        m = Matrix(*(np.array([x]) for x in parts))
        positions, controls, _ = self.model.predict(m)
        if positions[0] is None:
            raise ValueError("No usable cached samples at this time")
        pp = self.model.position_probs(m)[0]
        cp = self.model.control_probs(m)[0]
        if not np.isfinite([*pp, *cp]).all():
            raise ValueError("Invalid position or control probabilities")
        top = CONTROLS.index(controls[0]) if controls[0] in ("A", "B") else None
        return Perception(
            frame.t,
            "standing" if positions[0] == "apart" else positions[0],
            float(pp.max()),
            top,
            ({}, {}),
            tracks.contact,
            dict(zip(POSITIONS, pp.tolist())),
            tuple(cp.tolist()),
            position_trained=True,
        )


class DangerModel:
    def __init__(self, stage=None):
        self.stage = stage

    def update(self, tracks: Tracks, perception: Perception) -> Danger:
        if self.stage is None:
            return Danger(tracks.t, 60.0, None, None, None)
        return self.stage.update(tracks, perception)


def position_model(data):
    from scripts.ufc_proof import newest_position

    from .position_model import PositionModel

    report = newest_position(data)
    if not report or not report.get("version"):
        raise ValueError("No current position model report")
    version = report["version"]
    if Path(version).name != version or version.startswith("."):
        raise ValueError("Invalid position version")
    folder = data / "models/position" / version
    if json.loads((folder / "report.json").read_text()) != report:
        raise ValueError("Position report version mismatch")
    identity = report.get("g1_identity")
    if report.get("missing_minimums") or not isinstance(identity, dict) or identity.get("verdict") != "pass":
        raise ValueError("G1 identity or pilot minimums not met")
    for protocol in ("fight", "fighter"):
        score = report.get("protocols", {}).get(protocol, {})
        checks = score.get("g1_contact", {})
        if score.get("missing") or any(
            checks.get(k) is not True for k in ("position_macro_f1", "control_accuracy", "joint")
        ):
            raise ValueError(f"G1 contact not passed for {protocol}")
        supported = report.get("supported_classes")
        scores = score.get("g2", {})
        if (
            not supported
            or set(scores) != set(supported)
            or any(v.get("verdict") != "pass" for v in scores.values())
        ):
            raise ValueError(f"G2 not passed for {protocol}")
    model = PositionModel.load(folder)
    if model.control is None:
        raise ValueError("No trained control model")
    return model, report


def danger_model(data, clock_of):
    from .danger import HORIZON, DangerStage

    # Pin both files to one published generation, even during a concurrent retrain.
    folder = (data / "danger/danger.json").resolve().parent
    report = json.loads((folder / "report.json").read_text())
    stage = DangerStage.load(folder, clock_of)
    if stage.horizon != HORIZON or report.get("horizon", HORIZON) != HORIZON:
        raise ValueError("Wrong danger horizon")
    trained = report.get("trained_heads", [])
    g3 = report.get("g3", {})
    passed = all(
        g3.get(k, {}).get("verdict") == "pass" and g3[k].get("horizon") == HORIZON
        for k in ("fight", "fighter")
    )
    # The trainer publishes possible only after the founder minimums. Finish has no gate yet.
    stage.heads = {
        k: stage.heads.get(k) if k in trained and (k == "possible" or k == "attempt" and passed) else None
        for k in ("possible", "attempt", "finish")
    }
    if not stage.trained:
        raise ValueError("No gated danger head available")
    return stage, report


class StateModel:
    def __init__(self):
        self.history = deque()

    def update(self, frame: Frame, perception: Perception, danger: Danger) -> FightState:
        win = (0.5, 0.5)
        momentum = None
        if frame.clock is not None and frame.round is not None:
            active = (frame.round - 1) * ROUND + frame.clock
            if self.history and active < self.history[-1][0]:
                self.history.clear()
            if self.history and active == self.history[-1][0]:
                self.history.pop()
            self.history.append((active, win[0]))
            while len(self.history) > 1 and self.history[1][0] <= active - 60:
                self.history.popleft()
            if self.history[0][0] <= active - 60:
                momentum = win[0] - self.history[0][1]
        return FightState(frame.t, win, momentum, False, ("Untrained placeholder",))
