"""Run the local fight vision skeleton or lock a footage split."""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer.vision.dataset import split
from ufc_analyzer.vision.pipeline import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    video = commands.add_parser("run")
    video.add_argument("video")
    video.add_argument("--boxes", type=float, nargs=8, required=True, help="X Y W H X Y W H")
    video.add_argument("--fps", type=float)
    video.add_argument("--out", type=Path, help="new JSONL file")
    commands.add_parser("split").add_argument("index")
    args = parser.parse_args(argv)
    try:
        if args.command == "split":
            result = split(args.index)
            for key in ("train", "validation", "test", "unseen_test_fighters"):
                print(key, len(result[key]), *result[key])
            print("2026 retrospective | 2027+ sealed | sha256", result["sha256"])
            return

        print("Perception, danger and win forecast are untrained placeholders.")
        boxes = args.boxes[:4], args.boxes[4:]
        totals = Counter()
        for count, row in enumerate(run(args.video, boxes, fps=args.fps, out=args.out), 1):
            tracks = row["tracks"]
            totals.update(row["stage_ms"])
            a, b = row["state"]["win"]
            status = " ".join(body["status"] for body in tracks["bodies"])
            cut = "cut " if tracks["cut"] else ""
            print(f"{row['t']:.3f}s {cut}{status} | position unknown | danger unknown | win {a:.0%}/{b:.0%}")
        print(f"{count} processed | {row['processed_fps']:.2f} fps | {row['dropped']} dropped")
        print("Mean ms/frame", *(f"{k}={v / count:.3f}" for k, v in totals.items()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
