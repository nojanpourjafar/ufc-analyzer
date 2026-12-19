"""Measure contact-region presence with continuous 1 Hz tracking, replayed from recorded detections.

    python -m scripts.ufc_containment record DIR     # decode once per fight, store pose detections
    python -m scripts.ufc_containment score DIR      # replay tracking from cached images and score

A cold per-frame replay (fresh tracker on each of the 25 frozen frames) under-reports: production carries
the contact region from one second to the next, so only continuous replay matches the cached tracks.
Frames are the 25 frozen timestamps per fight; CONTACT lists the hand-labelled contact frame indices.
"""

import bisect
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer.vision import pose
from ufc_analyzer.vision.contact_features import SAMPLE_SECONDS
from ufc_analyzer.vision.dataset import INDEX, load_index
from ufc_analyzer.vision.types import Frame

SIZE = (640, 360)
# Hand-labelled contact frames among each fight's 25 frozen timestamps (93 in all; the other 107 are apart).
CONTACT = {
    "401817810": "5-9 12-19",
    "401626640": "1-7 10-15 17 20-24",
    "401436431": "24",
    "401362128": "2 4 12-21 23-24",
    "401419371": "1 4 6 13 14 15 21-24",
    "401867610": "1 2 4 5 8-11 13-16 18-20 22",
    "401766386": "13 14 16 22 23",
    "401760308": "3-6 14-24",
}


def indices(text):
    out = set()
    for part in text.split():
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def frozen_times(live):
    ts = [x + 0.75 for s, e in live for x in range(int(s) + 7, int(e) - 2, 5)]
    return [ts[math.floor(i * (len(ts) - 1) / 24)] for i in range(25)]


def record(folder):
    import cv2
    from onnxruntime import InferenceSession

    session = InferenceSession(str(pose.DEFAULT_MODEL), providers=["CPUExecutionProvider"])
    Path(folder).mkdir(parents=True, exist_ok=True)
    for item in load_index(INDEX):  # one fight, one decode at a time
        target = Path(folder) / f"f_{item['fight_id']}.pkl"
        if target.exists():
            continue
        cap = cv2.VideoCapture(str(Path("data/videos") / item["path"]))
        frames = []
        for i, (start, end) in enumerate(item["live"]):
            times = np.arange(start + 6, end - 2, SAMPLE_SECONDS)
            if i == 0 and item.get("boxes_at", start + 3) == start + 3:
                times = np.r_[start + 3, times]
            for t in times:
                cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
                ok, image = cap.read()
                if not ok:
                    continue
                image = cv2.resize(image, SIZE)
                found = [(b.copy(), j.copy(), s) for b, j, s in pose.detections(session, image)]
                frames.append(
                    (
                        float(t),
                        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes(),
                        found,
                    )
                )
        saved = {"fight": item["fight_id"], "boxes": item["boxes"], "live": item["live"], "frames": frames}
        with open(f"{target}.tmp", "wb") as out:
            pickle.dump(saved, out)
        Path(f"{target}.tmp").replace(target)
        print(item["fight_id"], len(frames), flush=True)


def replay(data):
    """Continuous 1 Hz tracking over recorded detections: [(t, None | (contact, statuses))]."""
    import cv2

    current = {}
    original = pose.detections
    pose.detections = lambda session, image: iter(current["people"])
    try:
        rows = []
        tracker = _tracker(data["boxes"])
        for t, jpg, people in data["frames"]:
            image = cv2.imdecode(np.frombuffer(jpg, np.uint8), 1)
            current["people"] = [(b.copy(), j.copy(), s) for b, j, s in people]
            result = tracker.update_live(Frame(t, image), data["live"])
            rows.append(
                (
                    t,
                    None
                    if result is None
                    else (result.contact is not None, [b.status for b in result.bodies]),
                )
            )
        return rows
    finally:
        pose.detections = original


def _tracker(boxes):
    import onnxruntime

    real = onnxruntime.InferenceSession
    onnxruntime.InferenceSession = lambda *a, **k: object()
    try:
        return pose.PoseTracker(boxes, "unused")
    finally:
        onnxruntime.InferenceSession = real


def score(folder):
    present = false = 0
    both = total = 0
    parts = []
    for item in load_index(INDEX):
        fid = item["fight_id"]
        with open(Path(folder) / f"f_{fid}.pkl", "rb") as fh:
            data = pickle.load(fh)
        rows = [r for r in replay(data) if r[1] is not None]
        starts = [r[0] for r in rows]
        contact = indices(CONTACT[fid])
        h = f = 0
        for i, t in enumerate(frozen_times(item["live"])):
            on = rows[max(bisect.bisect_left(starts, t) - 1, 0)][1][0]  # the sample at or just before t
            if i in contact:
                h += on
            else:
                f += on
        both += sum(all(s == "tracked" for s in r[1][1]) for r in rows)
        total += len(rows)
        present, false = present + h, false + f
        parts.append(f"{fid}:{h}/{len(contact)}({f})")
    print(f"region presence {present}/93 ({present / 93:.1%}) contact frames; {false}/107 apart frames")
    print("verified overlap: unknown (contact timestamps have no reference boxes)")
    print(f"both fighters tracked on {both}/{total} live samples")
    print(" ".join(parts))
    return present, false


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("record", "score"))
    parser.add_argument("folder")
    args = parser.parse_args()
    if not INDEX.exists():
        raise SystemExit(
            f"{INDEX} is missing: it indexes your own footage, which the repo does not ship "
            '(add it with python -m scripts.ufc_fightvision add; see INPLAY.md "Fight vision")'
        )
    {"record": record, "score": score}[args.action](args.folder)
