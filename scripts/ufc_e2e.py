"""Run one whole fight through every stage, frame by frame, and measure speed, delay and determinism.

    python -m scripts.ufc_e2e [--fight ID] [--pose MODEL] [--out PATH]  (default: data/e2e/<fight>-<timestamp>.json)

Stages in order: decode, pose, contact, perception, danger, fight state, paper decision. Frames are
sampled like the cache builder samples them (one per second at 640x360, inside the reviewed live
intervals). Three passes run one after another, never two decodes at once: baseline, network off
(sockets blocked in-process) and odds removed. The model outputs of all three must hash the same.
Perception and danger are untrained placeholders until a trained model exists, and are labelled so.
"""

import argparse
import hashlib
import json
import resource
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ufc_windows import clock_of
from ufc_analyzer import paper
from ufc_analyzer.vision import fight_state
from ufc_analyzer.vision.contact_features import SAMPLE_SECONDS
from ufc_analyzer.vision.danger import DangerStage
from ufc_analyzer.vision.dataset import INDEX, load_index
from ufc_analyzer.vision.pose import DEFAULT_MODEL, PoseTracker, _appearance
from ufc_analyzer.vision.stages import Perceiver
from ufc_analyzer.vision.types import Frame

ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, ArithmeticError)
STAGES = ("decode", "pose", "contact", "perception", "danger", "state", "decision")
SIZE = (640, 360)
MIN_AVAILABLE_MB = 600
EDGE = 0.03  # net edge after fees that would trigger a paper buy
# Fights whose windows tuned the contact stage (labels/contact.jsonl); the default fight is not one of them.
DEFAULT_FIGHT = "401436431"


def available_mb():
    """Free + inactive + speculative memory, from vm_stat (macOS)."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    pages = {
        k: int(v.strip(" .")) for k, v in (line.split(":") for line in out.splitlines()[1:] if ":" in line)
    }
    return sum(pages[k] for k in ("Pages free", "Pages inactive", "Pages speculative")) * page / 2**20


@contextmanager
def network_off():
    """Make every socket connect or name lookup fail; yields a list of attempts."""
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args[:2])
        raise OSError("network disabled")

    saved = [(socket.socket, "connect"), (socket.socket, "connect_ex"), (socket, "getaddrinfo")]
    originals = [getattr(owner, name) for owner, name in saved]
    for owner, name in saved:
        setattr(owner, name, refuse)
    try:
        yield attempts
    finally:
        for (owner, name), original in zip(saved, originals):
            setattr(owner, name, original)


def schedule(item):
    """Sample times, as the cache builder takes them: opening boxes first, then each live interval."""
    live = item["live"]
    first = item.get("boxes_at", live[0][0] + 3)
    times = [first]
    for start, end in live:
        times += list(np.arange(start + 6, end - 2, SAMPLE_SECONDS))
    return times


def decide(state, odds):
    """Paper decision beside the market. The odds only come in here, after the model has spoken."""
    if odds is None:
        return {"action": "none", "reason": "no odds"}
    if not state.trained:
        return {"action": "hold", "reason": "model untrained"}
    edges = [state.win[i] - odds[i] - paper.fee(1, odds[i]) for i in (0, 1)]
    side = int(np.argmax(edges))
    if edges[side] < EDGE:
        return {"action": "hold", "reason": "no edge after fees"}
    return {"action": "paper buy", "side": side, "edge": round(edges[side], 4)}


def swap_check(tracker, image, tracks):
    """True when both tracked bodies look more like the other slot's opening colours."""
    colours = getattr(tracker, "colours", None)
    bodies = tracks.bodies
    if colours is None or tracks.cut or tracks.contact or any(b.joints is None for b in bodies):
        return None
    seen = [_appearance(image, np.array(b.box), b.joints) for b in bodies]

    def cost(i, j):
        return np.linalg.norm(colours[i] - seen[j], axis=1).mean() / 255

    return cost(0, 1) + cost(1, 0) + 0.1 < cost(0, 0) + cost(1, 1)


def run_pass(item, source, tracker, *, odds, priors=None, total=3):
    """One whole fight. Returns the model-output hash, per-frame timings and counts."""
    import cv2

    live = item["live"]
    at = clock_of(live)
    perceiver = Perceiver()
    danger = DangerStage(clock_of=at)
    state = fight_state.StateModel()
    if priors is not None:
        state.start(*priors, total)
    contact_time = [0.0]
    if hasattr(tracker, "contacts"):
        update = tracker.contacts.update

        def timed(*args, **kwargs):
            t = perf_counter()
            try:
                return update(*args, **kwargs)
            finally:
                contact_time[0] += perf_counter() - t

        tracker.contacts.update = timed
    cap = cv2.VideoCapture(str(source))
    rate = cap.get(cv2.CAP_PROP_FPS)
    digest, rows, decisions = hashlib.sha256(), [], []
    counts = dict.fromkeys(
        ("frames", "non_live", "both_tracked", "lost", "contact", "cut", "swap_suspect", "slot_jump"), 0
    )
    errors, run_swap, previous, pos = [], 0, None, 0
    wall0 = perf_counter()
    try:
        for t in schedule(item):
            row = dict.fromkeys(STAGES, 0.0)
            target = round(t * rate)
            try:
                t0 = perf_counter()
                if target < pos or target - pos > 3 * rate:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    pos = target
                while pos < target:
                    cap.grab()
                    pos += 1
                ok, image = cap.read()
                pos += 1
                if not ok:
                    raise ValueError(f"cannot read frame at {t}")
                image = cv2.resize(image, SIZE)
                row["decode"] = perf_counter() - t0
                rc = at(t)
                frame = Frame(float(t), image, *(rc if rc else (None, None)))
                contact_time[0] = 0.0
                t0 = perf_counter()
                tracks = (
                    tracker.update_live(frame, live)
                    if hasattr(tracker, "update_live")
                    else tracker.update(frame)
                )
                whole = perf_counter() - t0
                row["contact"] = contact_time[0]
                row["pose"] = whole - contact_time[0]
                counts["frames"] += 1
                if tracks is None:
                    counts["non_live"] += 1
                    rows.append(row)
                    continue
                t0 = perf_counter()
                perception = perceiver.update(frame, tracks)
                row["perception"] = perf_counter() - t0
                t0 = perf_counter()
                dng = danger.update(tracks, perception)
                row["danger"] = perf_counter() - t0
                t0 = perf_counter()
                st = state.update(frame, perception, dng)
                row["state"] = perf_counter() - t0
                t0 = perf_counter()
                decision = decide(st, odds)
                row["decision"] = perf_counter() - t0
            except (
                *ERRORS,
                cv2.error,
            ) as exc:  # recorded, never swallowed: the run reports and exits nonzero
                errors.append(f"{t}: {type(exc).__name__}: {exc}")
                rows.append(row)
                continue
            rows.append(row)
            decisions.append(decision["action"])
            out = {
                "tracks": asdict(tracks),
                "perception": asdict(perception),
                "danger": asdict(dng),
                "state": asdict(st),
            }
            digest.update(json.dumps(out, default=lambda a: a.tolist(), allow_nan=False).encode())
            counts["cut"] += tracks.cut
            counts["contact"] += tracks.contact is not None
            tracked = [b.status == "tracked" for b in tracks.bodies]
            counts["both_tracked"] += all(tracked)
            counts["lost"] += not all(tracked) and tracks.contact is None
            swap = swap_check(tracker, image, tracks)
            run_swap = run_swap + 1 if swap else 0
            counts["swap_suspect"] += run_swap == 3  # three frames in a row make one suspect
            if previous is not None and not tracks.cut and all(tracked):
                for old, new in zip(previous, tracks.bodies):
                    if old is not None:
                        a, b = (np.array(x.box[:2]) + np.array(x.box[2:]) / 2 for x in (old, new))
                        counts["slot_jump"] += np.linalg.norm(a - b) > old.box[3]
            previous = tracks.bodies if all(tracked) and not tracks.cut else None
    finally:
        cap.release()
    wall = perf_counter() - wall0
    service = np.array([sum(r.values()) for r in rows])
    arrival = np.array(schedule(item)[: len(rows)]) - schedule(item)[0]
    finish, free = [], 0.0
    for a, s in zip(arrival, service):  # a live feed delivers frame t at stream time t
        free = max(a, free) + s
        finish.append(free)
    latency = np.array(finish) - arrival
    return {
        "model_output_sha256": digest.hexdigest(),
        "counts": counts,
        "errors": errors,
        "decisions": {k: decisions.count(k) for k in sorted(set(decisions))},
        "stage_seconds": {
            s: {
                "median": float(np.median([r[s] for r in rows])),
                "p95": float(np.percentile([r[s] for r in rows], 95)),
            }
            for s in STAGES
        }
        if rows
        else {},
        "end_to_end_seconds": {
            "service_median": float(np.median(service)) if rows else None,
            "service_p95": float(np.percentile(service, 95)) if rows else None,
            "live_latency_median": float(np.median(latency)) if rows else None,
            "live_latency_p95": float(np.percentile(latency, 95)) if rows else None,
            "live_latency_max": float(latency.max()) if rows else None,
        },
        "effective_fps": counts["frames"] / wall if wall else None,
        "video_seconds_per_wall_second": (arrival[-1] / wall) if len(arrival) > 1 and wall else None,
        "wall_seconds": wall,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,  # bytes on macOS
    }


def run_fight(item, source, make_tracker, *, odds=(0.5, 0.5), priors=None, total=3):
    passes = {}
    passes["baseline"] = run_pass(item, source, make_tracker(item), odds=odds, priors=priors, total=total)
    with network_off() as attempts:
        passes["network_off"] = run_pass(
            item, source, make_tracker(item), odds=odds, priors=priors, total=total
        )
        try:
            socket.create_connection(("192.0.2.1", 9), timeout=1)
            refused = False
        except OSError:
            refused = True
    passes["network_off"]["network_blocked"] = refused
    passes["network_off"]["connection_attempts_by_pipeline"] = len(attempts) - 1
    passes["odds_removed"] = run_pass(item, source, make_tracker(item), odds=None, priors=priors, total=total)
    hashes = {p["model_output_sha256"] for p in passes.values()}
    return {
        "passes": passes,
        "identical_model_output": len(hashes) == 1,
        "exceptions": sum(len(p["errors"]) for p in passes.values()),
    }


def headline(report):
    b, n = report["passes"]["baseline"], report["passes"]["network_off"]
    e = b["end_to_end_seconds"]
    same = "yes" if report["identical_model_output"] else "NO"
    vps = b["video_seconds_per_wall_second"] or 0
    lines = [
        f"Frames {b['counts']['frames']}; exceptions {report['exceptions']}; identical output, network blocked and odds removed: {same}",
        f"Latency per frame {e['service_median']:.3f} s median, {e['service_p95']:.3f} s p95",
        f"{b['effective_fps']:.1f} frames/s, {vps:.1f} s of video per wall second; peak memory {b['peak_rss_mb']:.0f} MB",
        f"Network blocked: {n['network_blocked']}, {n['connection_attempts_by_pipeline']} pipeline connection attempts",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fight", default=DEFAULT_FIGHT)
    ap.add_argument("--pose", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--selection", default="shortest indexed fight not used to tune contact; no split is frozen"
    )
    args = ap.parse_args(argv)
    if not INDEX.exists():
        raise SystemExit(
            f"{INDEX} is missing: it indexes your own footage, which the repo does not ship "
            '(see INPLAY.md "Fight vision" to create it)'
        )
    item = next(i for i in load_index(INDEX) if i["fight_id"] == args.fight)
    free = available_mb()
    if free < MIN_AVAILABLE_MB:
        raise SystemExit(f"Only {free:.0f} MB available; free memory first")
    try:
        from ufc_analyzer.inplay_history import priors

        prior = priors(item["date"], *item["names"])
    except (
        *ERRORS,
        StopIteration,
    ) as exc:  # pre-fight history is optional; the state stage then stays at 50/50
        print("No pre-fight history:", exc)
        prior = None
    report = run_fight(
        item, INDEX.parent / item["path"], lambda i: PoseTracker(i["boxes"], args.pose), priors=prior
    )
    report |= {
        "fight": args.fight,
        "selection": args.selection,
        "available_mb_at_start": round(free),
        "sample_seconds": SAMPLE_SECONDS,
        "frame_size": SIZE,
        "untrained": ["perception (placeholder)", "danger (no heads)", "video not used by fight state"],
        "odds": "synthetic 0.50/0.50 quote, not market data; decisions are not evidence",
    }
    # a default run never overwrites the saved evidence file; timestamped names stay apart
    out = args.out or Path("data/e2e") / f"{args.fight}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False, default=int) + "\n")
    print(headline(report))
    print(out)
    return 1 if report["exceptions"] or not report["identical_model_output"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
