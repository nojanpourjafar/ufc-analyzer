"""RTMO person detections and conservative two-fighter identity assignment."""

from itertools import product

import numpy as np

from scripts.ufc_vision import overlap

from .stages import changed, scene, validate_boxes
from .types import Body, Frame, Tracks


def letterbox(image):
    import cv2

    h, w = image.shape[:2]
    scale = 640 / max(w, h)
    pad = (640 - np.array([w, h]) * scale) / 2
    affine = np.array([[scale, 0, pad[0]], [0, scale, pad[1]]])
    resized = cv2.warpAffine(image, affine, (640, 640), borderValue=(114, 114, 114))
    return resized.transpose(2, 0, 1)[None].astype(np.float32), scale, pad


def detections(session, image):
    tensor, scale, pad = letterbox(image)
    dets, keypoints = session.run(["dets", "keypoints"], {"input": tensor})
    for det, joints in zip(dets[0], keypoints[0], strict=True):
        if det[4] < 0.35 or not np.isfinite(det).all() or not np.isfinite(joints).all():
            continue
        corners = (det[:4].reshape(2, 2) - pad) / scale
        start, end = np.clip(corners, 0, image.shape[1::-1])
        if min(end - start) < 8:
            continue
        joints[:, :2] = (joints[:, :2] - pad) / scale
        yield np.r_[start, end - start], joints, float(det[4])


def _colour(image, box):
    x, y, w, h = box
    # Central strips avoid most background between the arms and legs.
    return np.array(
        [
            np.median(
                image[int(y + a * h) : int(y + b * h), int(x + 0.3 * w) : int(x + 0.7 * w)], axis=(0, 1)
            )
            for a, b in ((0.22, 0.46), (0.48, 0.68))
        ]
    )


class PoseTracker:
    def __init__(self, boxes, model):
        from onnxruntime import InferenceSession

        self.session = InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.boxes = np.array(boxes, dtype=float)
        self.velocity = np.zeros((2, 2))
        self.joints = [None, None]
        self.previous = None
        self.reidentify = False
        self.last = [None, None]

    def swap(self):
        """Reverse the slot identities for subsequent frames."""
        self.boxes = self.boxes[::-1]
        self.velocity = self.velocity[::-1]
        self.last.reverse()
        self.joints.reverse()
        if self.previous is not None:
            self.colours = self.colours[::-1]

    def _cost(self, i, candidate, t):
        box, joints, _, colour = candidate
        appearance = np.linalg.norm(self.colours[i] - colour, axis=1).mean() / 255
        if self.reidentify:
            return appearance
        if appearance > 0.48:
            return np.inf
        predicted = self.boxes[i].copy()
        shift = self.velocity[i] * min(t - self.last[i], 0.5)
        predicted[:2] += shift
        distance = np.linalg.norm(box[:2] - predicted[:2] + (box[2:] - predicted[2:]) / 2) / predicted[3]
        if distance > 0.8 or not 0.5 < box[3] / predicted[3] < 2:
            return np.inf
        old = self.joints[i]
        if old is not None:
            visible = (old[:, 2] > 0.3) & (joints[:, 2] > 0.3)
            if visible.any():
                delta = joints[visible, :2] - old[visible, :2] - shift
                distance += np.median(np.linalg.norm(delta, axis=1)) / predicted[3]
        return appearance + 0.3 * distance + 0.18 * (1 - overlap(predicted, box))

    def _assign(self, people, t):
        costs = [[self._cost(i, p, t) for p in people] for i in range(2)]
        # A missing slot is preferable to a weak or ambiguous match.
        # Compare raw colour distances before gating so near ties survive the comparison.
        missing = 0.44 if self.reidentify else 0.62
        choices = [*range(len(people)), None]
        ranked = []
        for pair in product(choices, repeat=2):
            if pair[0] is not None and pair[0] == pair[1]:
                continue
            cost = sum(missing if j is None else costs[i][j] for i, j in enumerate(pair))
            ranked.append((cost, pair))
        best, pair = min(ranked, key=lambda row: row[0])
        margin = 0.12 if self.reidentify else 0.06
        matches = tuple(
            j if all(other[i] == j or score - best >= margin for score, other in ranked) else None
            for i, j in enumerate(pair)
        )
        if self.reidentify and None in matches:
            return None, None
        return matches

    def update(self, frame: Frame) -> Tracks:
        image, t = frame.image, frame.t
        current = scene(image)
        cut = self.previous is not None and changed(self.previous, current)
        if self.previous is None:
            validate_boxes(self.boxes, image)
            self.colours = np.array([_colour(image, b) for b in self.boxes])
            self.last = [t, t]
        elif image.shape != self.shape:
            raise ValueError("Changing frame size requires a new clip")
        self.shape = image.shape
        self.previous = current
        self.reidentify |= cut
        people = [(b, j, s, _colour(image, b)) for b, j, s in detections(self.session, image)]
        bodies = []
        for i, match in enumerate(self._assign(people, t)):
            if match is None:
                bodies.append(Body("lost", None, None, 0.0))
                continue
            box, joints, score, _ = people[match]
            dt = t - self.last[i]
            if dt > 0 and not self.reidentify:
                self.velocity[i] = (box[:2] - self.boxes[i, :2]) / dt
            else:
                self.velocity[i] = 0
            self.boxes[i], self.joints[i], self.last[i] = box, joints, t
            bodies.append(Body("tracked", tuple(box.tolist()), joints, score))
        if all(body.status == "tracked" for body in bodies):
            self.reidentify = False
        return Tracks(t, tuple(bodies), cut)
