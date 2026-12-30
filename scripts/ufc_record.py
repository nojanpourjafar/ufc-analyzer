"""Record the next UFC card: public ESPN and Kalshi data with receipt times. Places no orders."""

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ufc_analyzer import inplay_record as record


def first_card(retry):
    while True:
        try:
            return record.next_card()
        except (*record.ERRORS, *record.SHAPE) as e:
            if not retry:
                raise SystemExit(f"cannot reach the schedule: {e}") from None
            print(f"cannot reach the schedule ({type(e).__name__}), retrying in 30 s", flush=True)
            time.sleep(30)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="say READY or what to fix (under a minute)")
    mode.add_argument("--next", action="store_true", help="print the next card and exit")
    mode.add_argument("--summary", type=Path, metavar="FILE", help="report coverage and gaps of a recording")
    mode.add_argument("--export", type=Path, metavar="FILE", help="write replay inputs from a recording")
    p.add_argument("--event", help="ESPN event ID, with --date, instead of the next card")
    p.add_argument("--date", help="that event's start, e.g. 2027-01-16T22:00Z")
    p.add_argument("--folder", type=Path, default=record.FOLDER)
    p.add_argument(
        "--linger", type=float, default=record.LINGER, help="seconds to record after the last bout"
    )
    args = p.parse_args()
    for file in (args.summary, args.export):
        if file and not file.is_file():
            p.error(f"no recording at {file}")
    if args.summary:
        print(record.summary(args.summary))
        return
    if args.export:
        print(*record.export(args.export), sep="\n")
        return
    if args.check:
        seen, problems = record.check(args.folder)
        print(*seen, sep="\n")
        if problems:
            raise SystemExit("NOT READY: " + "; ".join(problems))
        print("READY. Start the recorder, keep the charger in and the lid open.")
        return
    if bool(args.event) != bool(args.date):
        p.error("--event and --date go together")
    if args.event:
        card = {"id": args.event, "name": args.event, "start": record.stamp(args.date)}
    else:
        card = first_card(retry=not args.next)
    when = datetime.fromtimestamp(card["start"]).astimezone()
    print(f"{card['name']} (event {card['id']}), first bout {when:%a %d %b %Y %H:%M %Z}", flush=True)
    if args.next:
        return
    args.folder.mkdir(parents=True, exist_ok=True)
    path = args.folder / f"card-{card['id']}.sqlite"
    with path.with_suffix(".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"another recorder is already writing {path}") from None
        print(f"Recording to {path}. Leave this running; Ctrl-C stops it and a rerun resumes.", flush=True)
        if shutil.which("caffeinate"):  # keeps the Mac awake until this process ends
            subprocess.Popen(["caffeinate", "-is", "-w", str(os.getpid())])
        recorder = record.Recorder(card, path, log=lambda text: print(text, flush=True))
        try:
            recorder.run(args.linger)
        except KeyboardInterrupt:
            print("stopped by hand")
        finally:
            recorder.close()
            print(record.summary(path))


if __name__ == "__main__":
    main()
