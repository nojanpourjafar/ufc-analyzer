"""Stream a constant-frame-rate local video through the four vision stages."""

import json
import math
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from .stages import DangerModel, Perceiver, StateModel, Tracker
from .types import Frame


def run(source, boxes, *, fps=None, out=None):
    """Yield JSON-compatible records. FPS limits sampling, processed_fps measures throughput."""
    import cv2

    if not Path(source).is_file():
        raise ValueError("Expected a local video")
    if fps is not None and not 0 < fps < math.inf:
        raise ValueError("Expected a positive finite target fps")
    tracker, perceiver, danger_model, state_model = Tracker(boxes), Perceiver(), DangerModel(), StateModel()
    cap = cv2.VideoCapture(str(source))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < rate < math.inf:
            raise ValueError("Unreadable video or missing frame rate")
        target = min(fps or rate, rate)
        processed = dropped = 0
        start = perf_counter()
        with Path(out).open("x") if out is not None else nullcontext() as stream:
            while True:
                ok, image = cap.read()
                if not ok:
                    if not processed:
                        raise ValueError("Could not decode first frame")
                    break
                index = processed + dropped
                frame = Frame(index / rate, image)
                t0 = perf_counter()
                tracks = tracker.update(frame)
                t1 = perf_counter()
                perception = perceiver.update(frame, tracks)
                t2 = perf_counter()
                danger = danger_model.update(tracks, perception)
                t3 = perf_counter()
                state = state_model.update(frame, perception, danger)
                t4 = perf_counter()
                processed += 1
                while (processed + dropped) * target < processed * rate and cap.grab():
                    dropped += 1
                record = {
                    "t": frame.t,
                    "tracks": asdict(tracks),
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
    finally:
        cap.release()
