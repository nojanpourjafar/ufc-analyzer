"""Stream a constant-frame-rate local video through the four vision stages."""

import hashlib
import json
import math
import os
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from .contact_features import SAMPLE_SECONDS
from .dataset import file_hash
from .identity import opening, references, shown
from .pose import PoseTracker
from .stages import DangerModel, Perceiver, StateModel, Tracker, scene
from .types import Body, ContactRegion, Frame, Tracks

# Bump when pose assignment, broadcast filtering or sampling changes.
TRACKER_VERSION = 13
POSE_ROW = np.dtype(
    [
        ("t", "f8"),
        ("dropped", "i8"),
        ("cut", "?"),
        ("contact", "f8", (4,)),
        ("since", "f8"),
        ("members", "u1"),
        ("identity", "i1", (2,)),
        ("shown", "f4", (2,)),
        ("boxes", "f8", (2, 4)),
        ("confidence", "f8", (2,)),
        ("joints", "f4", (2, 17, 3)),
    ]
)


def _cache(video_hash, pose, fps, boxes, *, live=None, boxes_at=None):
    key = json.dumps(
        [
            TRACKER_VERSION,
            video_hash,
            file_hash(pose),
            float(fps) if fps else None,
            np.asarray(boxes, dtype=float).tolist(),
            live,
            boxes_at,
        ],
        allow_nan=False,
    )
    path = Path("data/pose") / (hashlib.sha256(key.encode()).hexdigest() + ".npz")
    if not path.exists():
        return path, key, None
    try:
        with np.load(path, allow_pickle=False) as data:
            rows = data["rows"]
            if data["key"].item() != key or rows.dtype != POSE_ROW or rows.ndim != 1 or not len(rows):
                raise ValueError
    except (BadZipFile, KeyError, ValueError, EOFError) as exc:
        raise ValueError(f"Stale or invalid pose cache: {path}") from exc
    return path, key, rows


def _save_cache(path, key, rows, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            np.savez_compressed(tmp, key=key, rows=np.array(rows), **metadata)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _pack(tracks, dropped, contact=None):
    row = np.zeros((), POSE_ROW)
    if region := tracks.contact:
        row["contact"] = region.box
        row["since"], row["members"] = region.since, region.members
        row["identity"] = region.identity or (-1, -1)
        row["shown"] = region.shown
    elif contact is not None:
        row["contact"] = contact
        row["since"], row["members"], row["identity"] = tracks.t, 2, -1
    row["t"], row["dropped"], row["cut"] = tracks.t, dropped, tracks.cut
    for i, body in enumerate(tracks.bodies):
        if body.status == "tracked":
            row["boxes"][i], row["confidence"][i], row["joints"][i] = body.box, body.confidence, body.joints
    return row


def _unpack(row):
    bodies = tuple(
        Body("tracked", tuple(box.tolist()), joints, float(score)) if score else Body("lost", None, None, 0.0)
        for box, joints, score in zip(row["boxes"], row["joints"], row["confidence"])
    )
    contact = None
    if row["contact"][2] > 0:
        identity = tuple(row["identity"].tolist())
        contact = ContactRegion(
            tuple(row["contact"].tolist()),
            float(row["since"]),
            int(row["members"]),
            None if identity[0] < 0 else identity,
            tuple(row["shown"].tolist()),
        )
    return Tracks(float(row["t"]), bodies, bool(row["cut"]), contact)


def _draw(image, tracks, contact=None):
    import cv2

    if contact is not None:
        x, y, w, h = map(int, contact)
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 230, 230), 2)
        cv2.putText(image, "Possible contact", (x, max(18, y)), 0, 0.6, (0, 230, 230), 2)
    edges = [
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 4),
        (5, 6),
        (5, 7),
        (7, 9),
        (6, 8),
        (8, 10),
        (5, 11),
        (6, 12),
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
    ]
    for slot, body in enumerate(tracks.bodies):
        color = ((233, 180, 86), (0, 159, 230))[slot]
        if body.box is None:
            label, origin = f"{slot} lost", (8, 20 + slot * 22)
        else:
            x, y, w, h = map(int, body.box)
            label, origin = str(slot), (x, max(18, y))
            if body.joints is None:
                cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            else:
                points = np.rint(body.joints[:, :2]).astype(int)
                for a, b in edges:
                    if min(body.joints[a, 2], body.joints[b, 2]) > 0.3:
                        cv2.line(image, points[a], points[b], color, 2, cv2.LINE_AA)
        cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def run(source, boxes, *, fps=None, out=None, pose=None, overlay=None):
    """Yield JSON-compatible records. FPS limits sampling, processed_fps measures throughput."""
    import cv2

    if not Path(source).is_file():
        raise ValueError("Expected a local video")
    if fps is not None and not 0 < fps < math.inf:
        raise ValueError("Expected a positive finite target fps")
    if overlay is not None and (Path(overlay).exists() or Path(overlay).suffix.lower() != ".avi"):
        raise ValueError("Expected a new AVI overlay path")
    cached = None
    if pose is not None:
        path, key, cached = _cache(file_hash(source), pose, fps, boxes)
    pending = []
    if cached is None:
        tracker = Tracker(boxes) if pose is None else PoseTracker(boxes, pose)
    perceiver, danger_model, state_model = Perceiver(), DangerModel(), StateModel()
    cap = cv2.VideoCapture(str(source)) if cached is None or overlay is not None else None
    writer = None
    try:
        if cap is not None:
            rate = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not 0 < rate < math.inf:
                raise ValueError("Unreadable video or missing frame rate")
            target = min(fps or rate, rate)
        processed = dropped = 0
        start = perf_counter()
        with Path(out).open("x") if out is not None else nullcontext() as stream:
            while cached is None or processed < len(cached):
                if cap is not None:
                    ok, image = cap.read()
                    if not ok:
                        if (
                            not processed
                            or cached is not None
                            or processed + dropped < int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        ):
                            raise ValueError("Could not decode video frame")
                        break
                    frame = Frame((processed + dropped) / rate, image)
                else:
                    # Pose-only replay has no pixels. The downstream placeholders use time only.
                    frame = Frame(float(cached[processed]["t"]), np.empty((0, 0, 3), np.uint8))
                t0 = perf_counter()
                tracks = tracker.update(frame) if cached is None else _unpack(cached[processed])
                contact = tracks.contact.box if tracks.contact else None
                t1 = perf_counter()
                perception = perceiver.update(frame, tracks)
                t2 = perf_counter()
                danger = danger_model.update(tracks, perception)
                t3 = perf_counter()
                state = state_model.update(frame, perception, danger)
                t4 = perf_counter()
                if overlay is not None:
                    if writer is None:
                        with Path(overlay).open("xb"):
                            pass
                        writer = cv2.VideoWriter(
                            str(overlay), cv2.VideoWriter_fourcc(*"MJPG"), target, image.shape[1::-1]
                        )
                        if not writer.isOpened():
                            raise ValueError("Cannot open overlay writer")
                    _draw(image, tracks, contact)
                    writer.write(image)
                processed += 1
                if cap is not None:
                    while (processed + dropped) * target < processed * rate and cap.grab():
                        dropped += 1
                else:
                    dropped = int(cached[processed - 1]["dropped"])
                if pose is not None and cached is None:
                    pending.append(_pack(tracks, dropped))
                serialized = asdict(tracks)
                for body in serialized["bodies"]:
                    if body["joints"] is not None:
                        body["joints"] = body["joints"].tolist()
                record = {
                    "t": frame.t,
                    "tracks": serialized,
                    "possible_contact": contact,
                    "perception": asdict(perception),
                    "danger": asdict(danger),
                    "state": asdict(state),
                    "stage_ms": {
                        "tracker": (t1 - t0) * 1000,
                        "perceiver": (t2 - t1) * 1000,
                        "danger": (t3 - t2) * 1000,
                        "state": (t4 - t3) * 1000,
                    },
                    "processed_fps": processed / (perf_counter() - start),
                    "dropped": dropped,
                }
                if stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                yield record
        if pending:
            _save_cache(path, key, pending)
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()


def schedule(item, *, include_preseed=False):
    """Forward runs start at the opening boxes. Offline caches can also sample earlier live frames."""
    live = item["live"]
    seed = item.get("boxes_at", live[0][0] + 3)
    times = {seed}
    for start, end in live:
        if start + 3 < end:
            times.add(start + 3)
        times.update(np.arange(start + 6, end - 2, SAMPLE_SECONDS))
    return sorted(t for t in times if include_preseed or t >= seed)


def cache_rounds(item, source, model):
    """Sample reviewed broadcast rounds in source seconds at 640x360."""
    import shutil

    import cv2

    seed = item.get("boxes_at", item["live"][0][0] + 3)
    path, key, cached = _cache(
        item["sha256"],
        model,
        None,
        item["boxes"],
        live=item["live"],
        boxes_at=seed,
    )
    if cached is not None:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tracker = PoseTracker(item["boxes"], model)
    cap = cv2.VideoCapture(str(source))
    rows, excluded, samples, seeds = [], [], [], [None, None]

    def read_frame(t):
        if shutil.disk_usage(path.parent).free < 12 * 2**30:
            raise OSError("Less than 12 GiB free")
        if not cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000):
            raise ValueError("Cannot seek video")
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Cannot read frame at {t}")
        return Frame(float(t), cv2.resize(image, (640, 360)))

    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        times = schedule(item, include_preseed=True)
        if times[0] < seed:
            # Match earlier bodies by seed appearance, without carrying contact or motion back.
            tracker.update(read_frame(seed))
            tracker.contacts.reset()
            tracker.reidentify = True
        for t in times:
            frame = read_frame(t)
            if t == times[0] < seed:
                tracker.previous = scene(frame.image)
            elif t == seed and times[0] < seed:
                tracker = PoseTracker(item["boxes"], model)
            tracks = tracker.update_live(frame, item["live"])
            if t == seed:
                seeds = opening(frame.image, getattr(tracker, "people", ()), item["boxes"])
            if tracks is None:
                excluded.append(t)
            else:
                rows.append(_pack(tracks, round(t * rate) - len(rows)))
                samples.append(getattr(tracker, "seen", []))
    finally:
        cap.release()
    if not rows:
        raise ValueError("No live samples")
    if refs := references(seeds, samples):
        for row, sample in zip(rows, samples):
            if row["contact"][2] > 0 and any(found := shown(sample, refs)):
                row["shown"] = found
    _save_cache(
        path,
        key,
        rows,
        excluded=excluded,
        sha256=item["sha256"],
        size=[640, 360],
        live=item["live"],
        boxes=item["boxes"],
    )
    return path
