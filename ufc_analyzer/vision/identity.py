"""Say which fighter a detected body is from the shorts alone, with no continuity from earlier frames.

Continuity is lost at every camera cut, and on the ground the two are rarely seen apart afterwards. Each
fighter's colours are learned over the whole fight, so this is for recorded footage only.
"""

import numpy as np

from scripts.ufc_vision import overlap

from .contact import shorts_signature
from .types import Body

# Measured on 8 broadcast fights; weaker thresholds named spectators, referees and misplaced hips.
_PERSON = 0.65  # detector score
_TORSO = 0.7  # confidence of both shoulders and both hips
_HEIGHT = 0.4  # longest box side as a share of the frame height
_DARK = 48  # brightest channel of the torso: officials wear black shirts
_MARGIN = 0.35  # histogram intersection with one fighter minus the other
_LIKE = 0.5  # and the intersection with the named fighter itself
_ALIKE = 0.6  # two references closer than this cannot be told apart


def _sim(a, b):
    return float(np.minimum(a, b).sum())


def signatures(image, people, torso_colour):
    """(signature, box) of each (box, joints, score) solid enough to be named."""
    out = []
    for box, joints, score in people:
        if (
            score < _PERSON
            or max(box[2:]) < _HEIGHT * image.shape[0]
            or joints[[5, 6, 11, 12], 2].min() < _TORSO
        ):
            continue
        if any(overlap(box, other) > 0.6 for _, other in out):
            continue
        signature = shorts_signature(image, Body("tracked", tuple(box), joints, score))
        if signature is not None and torso_colour(image, box, joints)[0].max() >= _DARK:
            out.append((signature, box))
    return out


def opening(image, people, boxes):
    """Each reviewed opening box's shorts signature, or None where no detection matches the box."""
    out = []
    for box in np.asarray(boxes, dtype=float):
        best = max(people, key=lambda p: overlap(box, p[0]), default=None)
        found = best is not None and overlap(box, best[0]) > 0.6
        out.append(shorts_signature(image, Body("tracked", tuple(box), best[1], best[2])) if found else None)
    return out


def references(seed, samples):
    """Both fighters' colours from the reviewed opening boxes plus every sample showing two separate people.

    seed is the pair of signatures at the opening boxes. Returns None when the two look alike.
    """
    if any(s is None for s in seed):
        return None
    pairs = [(a[0], b[0]) for a, b in (s for s in samples if len(s) == 2) if overlap(a[1], b[1]) < 0.1]
    refs = list(seed)
    for _ in range(3):
        found = [[seed[0]], [seed[1]]]
        for a, b in pairs:
            lean = _sim(a, refs[0]) + _sim(b, refs[1]) - _sim(a, refs[1]) - _sim(b, refs[0])
            if abs(lean) < 0.3:
                continue
            if lean < 0:
                a, b = b, a
            found[0].append(a)
            found[1].append(b)
        refs = [np.mean(f, axis=0) for f in found]
    return None if _sim(*refs) > _ALIKE else refs


def shown(sample, refs):
    """How strongly each fighter's shorts show in one sample; (0, 0) when nobody can be named."""
    out = [0.0, 0.0]
    for signature, _ in sample:
        like = _sim(signature, refs[0]), _sim(signature, refs[1])
        who = int(like[1] > like[0])
        margin = like[who] - like[1 - who]
        if margin >= _MARGIN and like[who] >= _LIKE:
            out[who] = max(out[who], margin)
    return tuple(out)
