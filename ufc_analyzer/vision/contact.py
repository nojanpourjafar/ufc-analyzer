"""Causal contact regions from pose candidates or replayed tracker observations."""

import numpy as np

from scripts.ufc_vision import overlap

from .types import Body, ContactRegion, Tracks

_LOST = (Body("lost", None, None, 0.0),) * 2
_MARGIN = 0.15
_EMPTY_SECONDS = 10.0  # carried region expires after this long without any detection
_APART_SAMPLES = 5  # consecutive clearly-apart samples that end a contact region
_FAR = 0.8  # bodies this many heights apart cannot be one exchange: end the region without waiting
_FAR_SCORE = (
    0.75  # ...but only when both detections are confident: a weak body far away is a referee or spectator
)
_PAD = (0.2, 0.1)  # measured: clipped heads/hips were 17-18% of region width short


def hsv_bins(image):
    """Bin BGR pixels like the shorts histograms, ignoring unstable hues in grey and black."""
    import cv2

    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    s[v < 32] = 0
    h[s < 64] = 0
    return h // 15, s // 64, v // 64


def shorts_signature(image, body):
    j = body.joints
    if image is None or j is None or min(j[11:13, 2]) <= 0.5:
        return None
    hips = j[11:13, :2].mean(0)
    offset = hips - j[5:7, :2].mean(0)
    if min(j[5:7, 2]) <= 0.5:
        offset = np.zeros(2)
    x, y = np.rint(hips + 0.14 * offset).astype(int)
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        return None
    radius = max(2, int(0.15 * np.linalg.norm(offset)))
    patch = image[max(0, y - radius) : y + radius, max(0, x - radius) : x + radius]
    histogram = np.zeros((12, 4, 4), dtype=np.float32)
    np.add.at(histogram, hsv_bins(patch), 1)
    return histogram / histogram.sum()


def _side(boxes):
    return np.sign(boxes[1, 0] + boxes[1, 2] / 2 - boxes[0, 0] - boxes[0, 2] / 2)


def _union(boxes):
    start = boxes[:, :2].min(0)
    end = (boxes[:, :2] + boxes[:, 2:]).max(0)
    return tuple(np.r_[start, end - start].tolist())


class ContactTracker:
    def __init__(self):
        self.signatures = [None, None]
        self.reset()

    def reset(self):
        """Forget continuity across shots while preserving the fighters' shorts histograms."""
        self.box = self.since = None
        self.collapsed = self.apart = 0
        self.empty = None
        self.side = 0
        self.identity = None

    def _padded(self, width, height):
        x, y, w, h = self.box
        px, py = _PAD[0] * w, _PAD[1] * h
        x0, y0, x1, y1 = max(x - px, 0), max(y - py, 0), min(x + w + px, width), min(y + h + py, height)
        return (x0, y0, x1 - x0, y1 - y0)

    def _learn(self, observed, boxes):
        if any(s is None for s in observed) or np.minimum(*observed).sum() > 1 - _MARGIN:
            return None
        if self.signatures[0] is None:
            self.signatures = observed
        else:
            if self.identity is None and self._match(observed, boxes) != (0, 1):
                return None
            self.signatures = [0.8 * old + 0.2 * new for old, new in zip(self.signatures, observed)]
        return (0, 1)

    def _match(self, observed, boxes):
        if self.signatures[0] is None or any(s is None for s in observed):
            return None
        scores = np.minimum(np.array(observed)[:, None], self.signatures).sum(axis=(2, 3, 4))
        # Both fighters must support opposite assignments. Entry side alone cannot identify anyone.
        margin = scores[:, 0] - scores[:, 1]
        if margin[0] * margin[1] >= 0 or scores.max(axis=1).min() < 0.35:
            return None
        agreement = self.side * _side(boxes) * np.sign(margin[0])
        if min(abs(margin)) < _MARGIN + (0.05 if agreement <= 0 else 0):
            return None
        return (0, 1) if margin[0] > 0 else (1, 0)

    def update(
        self, tracks: Tracks, image=None, *, overlap_box=None, size=(640, 360), candidates=()
    ) -> Tracks:
        """Use unassigned candidates for geometry only. Legacy replay may supply just the overlap box."""
        cut = tracks.cut
        was_active = cut and self.since is not None
        if cut:
            self.reset()

        fresh = self.box is None
        width, height = size if image is None else image.shape[1::-1]
        pair = [b for b in tracks.bodies if b.box is not None]
        known = len(pair) == 2
        for body in candidates:
            if len(pair) == 2:
                break
            if all(body.box != other.box for other in pair):
                pair.append(body)
        boxes = np.array([b.box for b in pair])
        members = len(pair)
        touching = overlap_box is not None and overlap_box[2] > 0
        apart = far = False
        if touching:
            self.box = tuple(map(float, overlap_box))
            members = 2
        elif members == 2:
            iou = overlap(*boxes)
            touching = iou >= 0.55
            gap = np.linalg.norm(np.diff(boxes[:, :2] + boxes[:, 2:] / 2, axis=0))
            weak_far = (
                iou < 0.2
                and gap > _FAR * boxes[:, 3].max()
                and min(b.confidence for b in pair) < _FAR_SCORE
                and self.box is not None
            )
            # A weak body far away (referee, spectator) neither widens the region nor counts as a separation.
            if not weak_far:
                self.box = _union(boxes)
            apart = iou < 0.2 and gap > 0.5 * boxes[:, 3].max() and not weak_far
            far = (
                known
                and iou < 0.2
                and gap > _FAR * boxes[:, 3].max()
                and min(b.confidence for b in pair) >= _FAR_SCORE
            )
        elif members == 1:
            x, y, w, h = boxes[0]
            pad = 0.5 * max(w, h)
            start = np.maximum([x - pad, y - pad], 0)
            end = np.minimum([x + w + pad, y + h + pad], [width, height])
            padded = np.r_[start, end - start]
            if self.box is None or overlap(np.array(self.box), boxes[0]) > 0:
                self.box = tuple(padded.tolist())
            else:
                members = 0  # A distant spectator cannot move the last known region.
        elif self.box is None:
            self.box = (0.1 * width, 0.0, 0.8 * width, float(height))

        if members == 0:
            self.empty = tracks.t if self.empty is None else self.empty
            if tracks.t - self.empty >= _EMPTY_SECONDS:
                # Nothing detected for too long: the carried region would only be a guess.
                self.since = self.box = None
                self.collapsed = self.apart = 0
                return Tracks(tracks.t, _LOST, cut)
        else:
            self.empty = None
        if self.since is None:
            if not self.collapsed:
                self.first = tracks.t
            self.collapsed = self.collapsed + 1 if members < 2 else 0
            if not touching and self.collapsed < (1 if fresh and members < 2 else 3):
                if known and apart:
                    self.identity = self._learn([shorts_signature(image, body) for body in pair], boxes)
                    self.side = _side(boxes)
                return Tracks(tracks.t, _LOST, True) if was_active else tracks
            self.since = tracks.t if touching else self.first
            self.collapsed = 0

        self.apart = (_APART_SAMPLES if far else self.apart + 1) if apart else 0
        if self.apart >= _APART_SAMPLES:
            self.identity = self._match([shorts_signature(image, body) for body in pair], boxes)
            self.since = None
            self.apart = 0
            bodies = _LOST
            if self.identity is not None:
                bodies = tuple(pair[i] for i in self.identity)
                self.side = _side(boxes) if self.identity == (0, 1) else -_side(boxes)
            return Tracks(tracks.t, bodies, cut)
        region = ContactRegion(
            self._padded(width, height), self.since, members, (0, 1) if self.identity is not None else None
        )
        return Tracks(tracks.t, _LOST, cut, region)
