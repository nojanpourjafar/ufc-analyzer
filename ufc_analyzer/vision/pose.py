"""RTMO person detections and conservative two-fighter identity assignment."""

from itertools import combinations, product
from pathlib import Path

import numpy as np

from scripts.ufc_vision import overlap

from .broadcast import live_shot
from .contact import ContactTracker
from .identity import signatures
from .stages import changed, scene, validate_boxes
from .types import Body, Frame, Tracks

DEFAULT_MODEL = Path("data/models/rtmo-s/end2end.onnx")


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


def _appearance(image, box, joints):
    # Sample the torso and trunks along the skeleton even when the body is tilted.
    if min(joints[[5, 6, 11, 12], 2]) < 0.3:
        return _colour(image, box)
    shoulders = joints[5:7, :2].mean(axis=0)
    hips = joints[11:13, :2].mean(axis=0)
    radius = max(2, int(np.linalg.norm(hips - shoulders) * 0.13))
    patches = []
    for center in ((shoulders + hips) / 2, hips + 0.14 * (hips - shoulders)):
        x, y = np.rint(center).astype(int)
        if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
            return _colour(image, box)
        patches.append(
            np.median(image[max(y - radius, 0) : y + radius, max(x - radius, 0) : x + radius], axis=(0, 1))
        )
    return np.array(patches)


def contact_region(image, people):
    """Possible contact only. Two distinct overlapping torsos give no slot identity."""
    height = image.shape[0]
    torso = [5, 6, 11, 12]
    large = [
        (b, j[torso, :2])
        for b, j, score in people
        if score >= 0.5
        and max(b[2:]) >= 0.4 * height
        and min(j[torso, 2]) > 0.5
        and _appearance(image, b, j)[0].max() >= 48
    ]
    for (a, j), (b, k) in combinations(large, 2):
        if overlap(a, b) < 0.55:
            continue
        if np.min(np.linalg.norm(j[:, None] - k, axis=2)) > 0.12 * min(max(a[2:]), max(b[2:])):
            continue
        delta = j - k
        if np.linalg.norm(delta.mean(0)) < 0.12 * max(max(a[2:]), max(b[2:])):
            continue
        start = np.minimum(a[:2], b[:2])
        end = np.maximum(a[:2] + a[2:], b[:2] + b[2:])
        return tuple(np.r_[start, end - start].tolist())
    return None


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
        self.contact = None
        self.contacts = ContactTracker()

    def _cost(self, i, candidate, t):
        box, joints, _, colour = candidate
        appearance = np.linalg.norm(self.colours[i] - colour, axis=1).mean() / 255
        if self.reidentify:
            return appearance + 0.08 * (1 - candidate[2])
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
        # A clear pair can change brightness together across camera angles.
        if self.reidentify and len(people) == 2 and min(p[2] for p in people) > 0.65:
            missing = 0.55
        choices = [*range(len(people)), None]
        ranked = []
        for pair in product(choices, repeat=2):
            if pair[0] is not None and pair[0] == pair[1]:
                continue
            cost = sum(missing if j is None else costs[i][j] for i, j in enumerate(pair))
            ranked.append((cost, pair))
        best, pair = min(ranked, key=lambda row: row[0])
        margin = 0.065 if self.reidentify else 0.06
        matches = tuple(
            j if all(other[i] == j or score - best >= margin for score, other in ranked) else None
            for i, j in enumerate(pair)
        )
        if self.reidentify:

            def reliable(i, j):
                if j is None:
                    return False
                box, joints, score, colour = people[j]
                shorts = np.linalg.norm(self.colours[:, 1] - colour[1], axis=1)
                torso = joints[11:13, :2].mean(0) - joints[5:7, :2].mean(0)
                if box[2] >= box[3]:
                    # A mixed body can have confident hips even when the face is hidden.
                    if (
                        score <= 0.85
                        or min(joints[[0, 5, 6, 11, 12], 2]) <= 0.8
                        or np.linalg.norm(torso) <= 0.18 * box[2]
                    ):
                        return False
                elif torso[1] <= 0.18 * box[3]:
                    return False
                return score >= 0.65 and shorts[i] < 105 and shorts[1 - i] - shorts[i] > 32

            matches = tuple(j if reliable(i, j) else None for i, j in enumerate(matches))
            return self._by_elimination(people, matches, costs, missing, reliable)
        return matches

    def _by_elimination(self, people, matches, costs, missing, reliable):
        """Fill the one empty slot with the only body that passes the same identity check as a match."""
        if matches.count(None) != 1:
            return matches
        i = matches.index(None)
        left = [
            j
            for j, (box, *_) in enumerate(people)
            if j != matches[1 - i]
            and box[3] >= 0.3 * self.shape[0]
            and costs[i][j] < missing
            and reliable(i, j)
        ]
        # Two verified candidates are ambiguous, so the slot stays lost.
        if len(left) != 1:
            return matches
        return tuple(left[0] if k == i else m for k, m in enumerate(matches))

    def update(self, frame: Frame) -> Tracks:
        return self._track(frame, list(detections(self.session, frame.image)))

    def update_live(self, frame: Frame, live) -> Tracks | None:
        people = list(detections(self.session, frame.image))
        self.people = people
        self.seen = signatures(frame.image, people, _appearance)
        if not live_shot(frame.t, live, frame.image, people) and (
            people or not any(start <= frame.t < end for start, end in live)
        ):
            self.contact = None
            self.contacts.reset()
            self.reidentify = True
            return None
        return self._track(frame, people, broadcast=True)

    def _track(self, frame, people, *, broadcast=False) -> Tracks:
        self.contact = None
        image, t = frame.image, frame.t
        unique = []
        for b, j, s in sorted(people, key=lambda p: -p[2]):
            if any(overlap(b, p[0]) > 0.48 for p in unique):
                continue
            colour = _appearance(image, b, j)
            # Ignore small spectators and officials in dark shirts on broadcast shots.
            if broadcast and (max(b[2:]) < 0.30 * image.shape[0] or colour[0].max() < 48):
                continue
            unique.append((b, j, s, colour))
        current = scene(image)
        cut = self.previous is not None and changed(self.previous, current)
        if self.previous is None:
            validate_boxes(self.boxes, image)
            self.colours = np.array([_colour(image, b) for b in self.boxes])
            for i, box in enumerate(self.boxes):
                match = max(unique, key=lambda p: overlap(box, p[0]), default=None)
                if match and overlap(box, match[0]) > 0.6:
                    self.colours[i] = match[3]
            self.last = [t, t]
        elif image.shape != self.shape:
            raise ValueError("Changing frame size requires a new clip")
        self.shape = image.shape
        self.previous = current
        self.reidentify |= cut or t - min(self.last) > 1

        candidates = [Body("tracked", tuple(b.tolist()), j, s) for b, j, s, _ in unique]
        bodies = tuple(
            candidates[m] if m is not None else Body("lost", None, None, 0.0) for m in self._assign(unique, t)
        )
        if any(body.box is None for body in bodies):
            self.contact = contact_region(image, people)
        tracks = self.contacts.update(
            Tracks(t, bodies, cut),
            image,
            overlap_box=self.contact,
            candidates=(
                b for b in candidates if b.confidence >= 0.5 and max(b.box[2:]) >= 0.4 * image.shape[0]
            ),
        )
        for i, body in enumerate(tracks.bodies):
            if body.box is None:
                continue
            box = np.asarray(body.box)
            dt = t - self.last[i]
            if dt > 0 and not self.reidentify:
                self.velocity[i] = (box[:2] - self.boxes[i, :2]) / dt
            else:
                self.velocity[i] = 0
            self.boxes[i], self.joints[i], self.last[i] = box, body.joints, t
        if tracks.contact is not None:
            self.reidentify = True
        elif all(body.status == "tracked" for body in tracks.bodies):
            self.reidentify = False
        return tracks
