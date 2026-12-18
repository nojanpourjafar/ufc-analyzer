"""Symmetric features for one contact window, from the Tracks of its trailing seconds.

Swapping fighters A and B swaps the per-fighter vectors exactly and leaves the shared vector unchanged.
Only geometry, motion and pose fragments go in: no names, odds, crowd or pretrained image features.
"""

import numpy as np

from ufc_analyzer.vision.types import Body, ContactRegion, Tracks

WINDOW_SECONDS = 4.0
SAMPLE_SECONDS = 1.0  # spacing of cached tracker samples; a window then holds about four of them
SHARED = (
    "contact_frac",
    "both_tracked_frac",
    "cut_frac",
    "aspect",
    "members",
    "region_speed",
    "region_height_spread",
    "identity_known_frac",
    "joint_frac",
)
FIGHTER = ("tracked_frac", "joint_frac", "y_rel", "height_rel", "aspect", "speed")
GEOMETRY = ("contact_frac", "aspect", "members")  # the small set the baseline models use


def swap_tracks(tracks):
    """The same footage with the two slots exchanged."""

    def flip(contact: ContactRegion | None):
        if contact is None or contact.identity is None:
            return contact
        a, b = contact.identity
        return ContactRegion(contact.box, contact.since, contact.members, (1 - b, 1 - a))

    return [Tracks(t.t, (t.bodies[1], t.bodies[0]), t.cut, flip(t.contact)) for t in tracks]


def _union(boxes):
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return x0, y0, x1 - x0, y1 - y0


def _reference(track):
    if track.contact is not None:
        return track.contact.box
    boxes = [b.box for b in track.bodies if b.status == "tracked" and b.box is not None]
    return _union(boxes) if len(boxes) == 2 else None


def _body_row(body: Body, ref):
    """tracked, confident-joint share, mean joint y vs the pair centre, height, log aspect, centre (x, y)."""
    if ref is None or body.box is None:
        return None
    x, y, w, h = body.box
    if w <= 0 or h <= 0 or ref[3] <= 0:
        return None
    joints = 0.0
    y_rel = 0.0
    if body.joints is not None:
        sure = body.joints[:, 2] > 0.5
        joints = float(sure.mean())
        if sure.any():
            y_rel = float((body.joints[sure, 1].mean() - (ref[1] + ref[3] / 2)) / ref[3])
    if not y_rel:
        y_rel = (y + h / 2 - (ref[1] + ref[3] / 2)) / ref[3]
    return [1.0, joints, y_rel, h / ref[3], np.log(w / h), x + w / 2, y + h / 2, ref[3]]


def _fighter(window, slot):
    rows, centres = [], []
    for track in window:
        row = (
            _body_row(track.bodies[slot], _reference(track))
            if track.bodies[slot].status == "tracked"
            else None
        )
        if row is not None:
            rows.append(row)
            centres.append((track.t, row[5], row[6], row[7]))
    out = np.zeros(len(FIGHTER))
    out[0] = len(rows) / len(window)
    if rows:
        mean = np.mean(rows, axis=0)
        out[1:5] = mean[1:5]
    if len(centres) > 1:
        c = np.array(centres)
        dt = np.diff(c[:, 0])
        keep = dt > 0
        if keep.any():
            step = np.hypot(np.diff(c[:, 1]), np.diff(c[:, 2]))[keep] / dt[keep] / c[1:, 3][keep]
            out[5] = step.mean()
    return out


def window_features(tracks, t_end, seconds=WINDOW_SECONDS):
    """Return (shared, fighter A, fighter B, has_data) for the trailing window ending at t_end."""
    window = [t for t in tracks if t_end - seconds < t.t <= t_end]
    shared = np.zeros(len(SHARED))
    if not window:
        return shared, np.zeros(len(FIGHTER)), np.zeros(len(FIGHTER)), False
    n = len(window)
    held = [t for t in window if t.contact is not None]
    shared[0] = len(held) / n
    shared[1] = sum(all(b.status == "tracked" for b in t.bodies) for t in window) / n
    shared[2] = sum(t.cut for t in window) / n
    joints = [
        sum(float((b.joints[:, 2] > 0.5).mean()) for b in t.bodies if b.joints is not None) / 2
        for t in window
    ]
    shared[8] = float(np.mean(joints))
    if held:
        boxes = np.array([t.contact.box for t in held], dtype=float)
        ok = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
        if ok.any():
            boxes = boxes[ok]
            shared[3] = float(np.mean(np.log(boxes[:, 2] / boxes[:, 3])))
            shared[6] = float(np.std(np.log(boxes[:, 3])))
            times = np.array([t.t for t, k in zip(held, ok) if k])
            if len(times) > 1:
                cx, cy = boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2
                dt = np.diff(times)
                keep = dt > 0
                if keep.any():
                    shared[5] = float(
                        (np.hypot(np.diff(cx), np.diff(cy))[keep] / dt[keep] / boxes[1:, 3][keep]).mean()
                    )
        shared[4] = float(np.mean([t.contact.members for t in held]))
        shared[7] = sum(t.contact.identity is not None for t in held) / len(held)
    return shared, _fighter(window, 0), _fighter(window, 1), True
