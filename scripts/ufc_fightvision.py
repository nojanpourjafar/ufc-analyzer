"""Run the fight vision pipeline on local footage and manage the local footage index and split."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.ufc_cli import cli_errors, new_output
from ufc_analyzer.vision.contact_features import WINDOW_SECONDS
from ufc_analyzer.vision.dataset import INDEX, _verify, add, check, load_index, split, training_entry
from ufc_analyzer.vision.pipeline import cache_rounds, run, schedule
from ufc_analyzer.vision.pose import DEFAULT_MODEL


def preflight(index, audit):
    """Check the trailing feature intervals without hashing or decoding any video."""
    entries = json.loads(Path(index).read_text())
    windows = json.loads(Path(audit).read_text())["windows"]
    if not windows:
        raise ValueError("Empty frozen audit")
    times = {
        item["fight_id"]: schedule(item, include_preseed=True)
        for item in entries
        if item.get("live") and item.get("boxes")
    }
    missing = [
        w["id"]
        for w in windows
        if not any(w["t1"] - WINDOW_SECONDS < t <= w["t1"] for t in times.get(w["fight"], ()))
    ]
    if missing:
        raise ValueError(f"{len(missing)} uncovered frozen windows: " + ", ".join(missing))
    return len(windows)


def _check_bouts(index):
    seen = set()
    for item in json.loads(Path(index).read_text()):
        pair = (item["date"], frozenset(item["athlete_ids"]))
        if pair in seen:
            raise ValueError(f"Duplicate bout: {item['fight_id']}")
        seen.add(pair)


def export_windows(fight, out, *, pilot_holdout=None):
    """Export up to three seconds of causal history, never across a round break."""
    from scripts.ufc_feedback import active_marks

    _check_bouts(INDEX)
    if pilot_holdout is None:
        item = training_entry(INDEX, fight)
    else:
        pilot = load_index(INDEX)
        if _verify(INDEX.with_suffix(".split.json"), pilot):
            raise ValueError("Pilot exports are disabled after the split is frozen")
        entries = {item["fight_id"]: item for item in pilot}
        if pilot_holdout == fight or pilot_holdout not in entries or fight not in entries:
            raise ValueError("Pilot requires two distinct indexed fights")
        item = entries[fight]
    marks = active_marks(fight, Path(item["path"]).name, item["sha256"])
    if not item.get("live"):
        raise ValueError("Review live intervals before exporting")
    with new_output(out) as staged, staged.open("x") as stream:
        for mark in marks:
            if mark["source"] != "person" or mark["repeat"] is not None:
                continue
            t = mark["t"]
            for start, end in item["live"]:
                if start <= t < end:
                    row = {**mark, "start": max(start, t - 3), "end": t}
                    if pilot_holdout is not None:
                        row["pilot_holdout"] = pilot_holdout
                    print(json.dumps(row, allow_nan=False), file=stream)
                    break


def review_moments(item, plays):
    """Map five-minute countdowns to reviewed live segments, skipping pauses."""
    for play in plays:
        kind = (play.get("type") or {}).get("text")
        if kind not in ("Submission Attempt", "Takedown", "Knockdown"):
            continue
        n = (play.get("period") or {}).get("number")
        remaining = (play.get("clock") or {}).get("value")
        if type(n) is not int or n < 1 or type(remaining) not in (float, int) or not 0 < remaining <= 300:
            continue
        elapsed = n * 300 - remaining
        for start, end in item["live"]:
            if elapsed < end - start:
                yield {
                    "fight": item["fight_id"],
                    "video": Path(item["path"]).name,
                    "sha256": item["sha256"],
                    "t": start + elapsed,
                    "source": "play-by-play",
                    "kind": kind,
                }
                break
            elapsed -= end - start


def queue_plays():
    import sqlite3
    from contextlib import closing

    from scripts import ufc_feedback as feedback

    pending = [q for q in feedback.read("review_queue.json", []) if q.get("source") != "play-by-play"]
    with closing(sqlite3.connect("file:data/archive.sqlite?mode=ro", uri=True)) as db:
        for item in load_index(INDEX):
            if not item.get("live") or item["date"][:4] >= "2027":
                continue
            fight = item["fight_id"]
            rows = db.execute(
                "SELECT plays FROM fights WHERE substr(id, -length(?)) = ?", ("/" + fight, "/" + fight)
            ).fetchall()
            moments = list(review_moments(item, json.loads(rows[0][0]))) if len(rows) == 1 else []
            print(fight, len(moments))
            for moment in moments:
                if moment not in pending:
                    pending.append(moment)
    feedback.save(feedback.ROOT / "review_queue.json", pending)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    export = commands.add_parser("export")
    export.add_argument("fight")
    export.add_argument(
        "--pilot-holdout",
        metavar="FIGHT",
        help="Perception pilot only: exclude this fight from training instead of using the date split",
    )
    export.add_argument("--out", type=Path, required=True)
    cache = commands.add_parser("cache")
    cache.add_argument("fight")
    cache.add_argument("--pose", type=Path, default=DEFAULT_MODEL)
    video = commands.add_parser("run")
    video.add_argument("video")
    video.add_argument("--boxes", type=float, nargs=8, required=True, help="X Y W H X Y W H")
    video.add_argument("--fps", type=float)
    video.add_argument("--out", type=Path, help="new JSONL file")
    video.add_argument(
        "--pose", type=Path, nargs="?", const=DEFAULT_MODEL, help="RTMO ONNX model (default RTMO-s)"
    )
    video.add_argument("--overlay", type=Path, help="new AVI file")
    for command in ("split", "freeze"):
        commands.add_parser(command).add_argument("index")
    commands.add_parser("preflight")
    commands.add_parser("check")
    commands.add_parser("queue")
    entry = commands.add_parser("add")
    entry.add_argument("video")
    for field in ("fight", "date", "source", "license"):
        entry.add_argument("--" + field, required=True)
    entry.add_argument("--athletes", nargs=2, required=True)
    entry.add_argument("--offset", type=float, default=0)
    args = parser.parse_args(argv)
    try:
        if args.command == "queue":
            return queue_plays()
        if args.command == "export":
            return export_windows(args.fight, args.out, pilot_holdout=args.pilot_holdout)
        audit = INDEX.parent.parent / "labels" / "audit.json"
        if args.command == "preflight":
            print(f"{preflight(INDEX, audit)} frozen windows, 0 uncovered by the sampling schedule")
            return
        if args.command == "cache":
            if audit.exists():
                preflight(INDEX, audit)
            for item in load_index(INDEX):
                if item["fight_id"] == args.fight and item.get("boxes") and item.get("live"):
                    print(cache_rounds(item, INDEX.parent / item["path"], args.pose))
                    return
            parser.error("Expected an indexed fight with live intervals and opening boxes")
        if args.command == "add":
            return add(
                args.video, args.fight, args.date, args.athletes, args.source, args.license, args.offset
            )
        if args.command == "check":
            return check()
        if args.command in ("split", "freeze"):
            _check_bouts(args.index)
            result = split(args.index, freeze=args.command == "freeze")
            print("Frozen" if result["frozen"] else "Open")
            for key in ("train", "validation", "test", "unseen_test_fighters"):
                print(key, len(result[key]), *result[key])
            print("2026 retrospective | 2027+ sealed | sha256", result["sha256"])
            return

        print("Perception, danger and win forecast are untrained placeholders.")
        boxes = args.boxes[:4], args.boxes[4:]
        totals = Counter()
        if args.out and args.overlay and args.out.resolve() == args.overlay.resolve():
            parser.error("Choose separate JSONL and AVI paths")
        with new_output(args.out) as out, new_output(args.overlay) as overlay:
            for count, row in enumerate(
                run(args.video, boxes, fps=args.fps, out=out, pose=args.pose, overlay=overlay), 1
            ):
                tracks = row["tracks"]
                totals.update(row["stage_ms"])
                a, b = row["state"]["win"]
                status = " ".join(body["status"] for body in tracks["bodies"])
                cut = "cut " if tracks["cut"] else ""
                print(
                    f"{row['t']:.3f}s {cut}{status} | position unknown | danger unknown | win {a:.0%}/{b:.0%}"
                )
        print(f"{count} processed | {row['processed_fps']:.2f} fps | {row['dropped']} dropped")
        print("Mean ms/frame", *(f"{k}={v / count:.3f}" for k, v in totals.items()))
    except FileNotFoundError as exc:
        if Path(exc.filename or "") == INDEX:
            raise SystemExit(
                f"{INDEX} is missing: it indexes your own footage, which the repo does not ship "
                '(add it with python -m scripts.ufc_fightvision add; see INPLAY.md "Fight vision")'
            )
        raise
    except (FileExistsError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    with cli_errors():
        main()
