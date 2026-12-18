"""Two manually initialized tracks and untrained inference stages."""

from collections import deque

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
    def update(self, frame: Frame, tracks: Tracks) -> Perception:
        return Perception(frame.t, "unknown", 0.0, None, ({}, {}))


class DangerModel:
    def update(self, tracks: Tracks, perception: Perception) -> Danger:
        return Danger(tracks.t, 60.0, None, None, None)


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
