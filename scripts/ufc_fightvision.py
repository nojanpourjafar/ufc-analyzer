"""Run the local fight vision skeleton or manage local footage."""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer.vision.dataset import add, check, split
from ufc_analyzer.vision.pipeline import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    video = commands.add_parser("run")
    video.add_argument("video")
    video.add_argument("--boxes", type=float, nargs=8, required=True, help="X Y W H X Y W H")
    video.add_argument("--fps", type=float)
    video.add_argument("--out", type=Path, help="new JSONL file")
    video.add_argument("--pose", type=Path, help="RTMO ONNX model")
    video.add_argument("--overlay", type=Path, help="new AVI file")
    for command in ("split", "freeze"):
        commands.add_parser(command).add_argument("index")
    commands.add_parser("check")
    entry = commands.add_parser("add")
    entry.add_argument("video")
    for field in ("fight", "date", "source", "license"):
        entry.add_argument("--" + field, required=True)
    entry.add_argument("--athletes", nargs=2, required=True)
    entry.add_argument("--offset", type=float, default=0)
    args = parser.parse_args(argv)
    try:
        if args.command == "add":
            return add(
                args.video, args.fight, args.date, args.athletes, args.source, args.license, args.offset
            )
        if args.command == "check":
            return check()
        if args.command in ("split", "freeze"):
            result = split(args.index, freeze=args.command == "freeze")
            print("Frozen" if result["frozen"] else "Open")
            for key in ("train", "validation", "test", "unseen_test_fighters"):
                print(key, len(result[key]), *result[key])
            print("2026 retrospective | 2027+ sealed | sha256", result["sha256"])
            return

        print("Perception, danger and win forecast are untrained placeholders.")
        boxes = args.boxes[:4], args.boxes[4:]
        totals = Counter()
        for count, row in enumerate(
            run(args.video, boxes, fps=args.fps, out=args.out, pose=args.pose, overlay=args.overlay), 1
        ):
            tracks = row["tracks"]
            totals.update(row["stage_ms"])
            a, b = row["state"]["win"]
            status = " ".join(body["status"] for body in tracks["bodies"])
            cut = "cut " if tracks["cut"] else ""
            print(f"{row['t']:.3f}s {cut}{status} | position unknown | danger unknown | win {a:.0%}/{b:.0%}")
        print(f"{count} processed | {row['processed_fps']:.2f} fps | {row['dropped']} dropped")
        print("Mean ms/frame", *(f"{k}={v / count:.3f}" for k, v in totals.items()))
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
