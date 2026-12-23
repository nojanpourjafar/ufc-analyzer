"""Estimate contact duration at one sample per live second on registered local fights.

`contact_seconds_corrected` includes weak samples confirmed at entry and removes apart samples
held until a confirmed exit. Weak detections after a pair was seen need three samples to
enter contact, so shorter unconfirmed exchanges can still be missed.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer.vision.danger import write_atomic
from ufc_analyzer.vision.dataset import INDEX, load_index
from ufc_analyzer.vision.pose import DEFAULT_MODEL, PoseTracker
from ufc_analyzer.vision.types import Frame


def frames(item):
    import cv2

    cap = cv2.VideoCapture(str(INDEX.parent / item["path"]))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        seed = item.get("boxes_at", item["live"][0][0] + 3)
        for start, end in item["live"]:
            pos = round(start * rate)
            if not rate >= 1 or not cap.set(cv2.CAP_PROP_POS_FRAMES, pos):
                raise ValueError("Cannot seek live interval")
            times = [s + 0.75 for s in range(start, end) if s + 0.75 >= seed]
            if start <= seed < end:
                times.insert(0, seed)
            for t in times:
                while pos <= round(t * rate):
                    if not cap.grab():
                        raise ValueError(f"Missing frame at {t}")
                    pos += 1
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame at {t}")
                yield Frame(t, cv2.resize(image, (640, 360)))
    finally:
        cap.release()


def census(item, tracker, samples):
    live = item["live"]
    seed = item.get("boxes_at", live[0][0] + 3)
    contact = apart = exchanges = exits = cuts = entry_lag = exit_lag = 0
    active = False
    for frame in samples:
        if frame.t == seed:
            tracker.update(frame)
            continue
        if any(frame.t == start + 0.75 for start, _ in live):
            tracker.contacts.reset()
            tracker.reidentify = True
            active = False
        pending_entry = tracker.contacts.collapsed
        pending_apart = tracker.contacts.apart  # The tracker clears this streak on exit.
        tracks = tracker.update_live(frame, live)
        if tracks is None:
            active = False
            continue
        if tracks.contact:
            contact += 1
            exchanges += int(not active)
            if not active and tracks.contact.since < tracks.t:
                entry_lag += pending_entry
        else:
            apart += 1
            if active:
                if tracks.cut:
                    cuts += 1
                else:
                    exits += 1
                    exit_lag += pending_apart
        active = tracks.contact is not None
    total = sum(end - start for start, end in live)
    return {
        "sample_seconds": 1,
        "fight_id": item["fight_id"],
        "contact_seconds": contact,
        "contact_seconds_corrected": contact + entry_lag - exit_lag,
        "apart_seconds": apart,
        "unobserved_seconds": total - contact - apart,
        "exchanges": exchanges,
        "exits": exits,
        "cut_ends": cuts,
    }


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)  # no options; gives --help
    if not INDEX.exists():
        raise SystemExit(
            f"{INDEX} is missing: it indexes your own footage, which the repo does not ship "
            '(add it with python -m scripts.ufc_fightvision add; see INPLAY.md "Fight vision")'
        )
    results = []
    for item in load_index(INDEX):
        result = census(item, PoseTracker(item["boxes"], DEFAULT_MODEL), frames(item))
        print(result, flush=True)
        results.append(result)
    Path("data").mkdir(exist_ok=True)
    write_atomic("data/census.json", json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors

    with cli_errors():
        main()
