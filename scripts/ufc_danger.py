"""Build danger labels, train the danger heads and score G3 in one command.

    python -m scripts.ufc_danger [--windows data/danger/windows.jsonl] [--out data/danger]

windows.jsonl holds the raw window features and proposal labels from scripts.ufc_windows.
Position and control probabilities are refit inside the holdouts. G3 is only reported at the minimum
sample size; below it the report lists what is missing.
"""

import argparse
import fcntl
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ufc_windows import audit_labels
from ufc_analyzer.market import name_key
from ufc_analyzer.vision import danger as dg
from ufc_analyzer.vision.dataset import load_index

DATA = Path(__file__).resolve().parent.parent / "data"


def build_labels(data=DATA):
    """(events, covered fights, round lengths). Covered = play-by-play exists, so no attempt there means none."""
    events = dg.founder_events(data / "labels" / "contact.jsonl")
    covered, lengths = set(), {}
    finish = {}
    if (data / "fights.csv").exists():  # local results file; a fresh clone has none
        results = pd.read_csv(
            data / "fights.csv", usecols=["method", "date", "fighter_a", "fighter_b", "round", "minutes"]
        )
        results = results[results["method"] == "Submission"]
        finish = {
            (r.date, frozenset((name_key(r.fighter_a), name_key(r.fighter_b)))): r
            for r in results.itertuples()
        }
    db = data / "archive.sqlite"
    if db.exists():
        with closing(sqlite3.connect(db)) as conn:
            fights = conn.execute("select id, day, a, b, plays from fights").fetchall()
        for key, day, a, b, plays in fights:
            fight = key.rsplit("/", 1)[-1]
            plays = json.loads(plays) if plays else []
            if not any(p["type"]["text"] == "Round Start" for p in plays):
                continue
            found, lengths[fight] = dg.pbp_events(fight, plays)
            covered.add(fight)
            events += found
            row = finish.get((day, frozenset((name_key(a), name_key(b)))))
            if row is not None:
                try:
                    events.append(dg.result_event(fight, row.round, row.minutes, lengths[fight]))
                except ValueError as e:
                    print(f"skipped finish: {e}", file=sys.stderr)
    return events, covered, lengths


def load_windows(path, covered, lengths):
    rows, dropped = [], 0
    for line in Path(path).read_text().splitlines() if Path(path).exists() else []:
        r = json.loads(line)
        r["fight"] = str(r["fight"])
        if r["fight"] not in covered:
            dropped += 1
            continue
        r["active"] = dg.active(r["round"], r["clock"], lengths[r["fight"]])
        rows.append(r)
    rows.sort(key=lambda r: (r["fight"], r["active"]))
    return rows, dropped


def validate_footage(rows):
    """Recheck footage at scoring time because an incomplete export leaves the previous feed in place."""
    items = load_index(DATA / "videos" / "index.json")
    shas = {item["fight_id"]: item["sha256"] for item in items}
    _, replaced, gone = audit_labels(DATA / "labels" / "contact.jsonl", shas)
    if replaced:
        raise ValueError("audit windows lost to replaced footage: " + ", ".join(replaced))
    if gone:
        raise ValueError("labeled or frozen audit fights missing from the index: " + ", ".join(gone))
    stale = {r["fight"] for r in rows if r["fight"] not in shas or r.get("sha256") != shas[r["fight"]]}
    if stale:
        raise ValueError("regenerate stale danger windows for: " + ", ".join(sorted(stale)))
    return {item["fight_id"]: item["athlete_ids"] for item in items}


def fit_gated_heads(rows, founder, g3, *, horizon=dg.HORIZON):
    """Heads are saved only past their gate: attempt after G3 passes under both holdouts, possible after enough founder windows."""
    rows = [r for r in rows if r.get("origin") != "audit"]
    x = [dg.row_features(r) for r in rows]
    heads = {"attempt": None, "possible": None, "finish": None}
    if (
        horizon == dg.HORIZON
        and g3
        and all(
            g3.get(p, {}).get("verdict") == "pass" and g3[p].get("horizon", horizon) == dg.HORIZON
            for p in ("fight", "fighter")
        )
    ):
        heads["attempt"] = dg.fit_head(x, [r["y"] for r in rows])
    labeled = [(xi, dg.possible_label(r, founder), r["fight"]) for xi, r in zip(x, rows)]
    labeled = [t for t in labeled if t[1] is not None]
    positives = [t for t in labeled if t[1]]
    if len(positives) >= dg.MINIMUMS["attempts"] and len({t[2] for t in positives}) >= dg.MINIMUMS["fights"]:
        heads["possible"] = dg.fit_head([t[0] for t in labeled], [t[1] for t in labeled])
    return heads


def publish(out, events, stage, report):
    """Keep the public filenames stable and switch all three with one rename."""
    out.mkdir(parents=True, exist_ok=True)
    current = out / ".danger-current"
    with (out / ".danger.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Stage under the same lock so pruning cannot remove another writer's run.
        run = Path(tempfile.mkdtemp(dir=out, prefix=".danger-"))
        try:
            (run / "labels.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            stage.save(run)
            (run / "report.json").write_text(report)
            paths = [out / name for name in ("labels.jsonl", "danger.json", "report.json")]
            # Preserve legacy flat files while installing the links, even if interrupted.
            if not current.is_symlink() and any(p.exists() for p in paths):
                old = Path(tempfile.mkdtemp(dir=out, prefix=".danger-old-"))
                for path in paths:
                    if path.exists():
                        (old / path.name).hardlink_to(path)
                current.symlink_to(old.name)
            previous = current.readlink().name if current.is_symlink() else None
            link = run / "link"
            for path in paths:
                target = Path(current.name) / path.name
                if not path.is_symlink() or path.readlink() != target:
                    link.symlink_to(target)
                    os.replace(link, path)
            link.symlink_to(run.name)
            os.replace(link, current)
        except (Exception, KeyboardInterrupt):
            if not current.is_symlink() or current.readlink().name != run.name:
                shutil.rmtree(run)
            raise
        for generation in out.glob(".danger-*"):
            if (
                generation.name not in (run.name, previous)
                and not generation.is_symlink()
                and generation.is_dir()
            ):
                shutil.rmtree(generation)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--windows", type=Path, default=DATA / "danger" / "windows.jsonl")
    p.add_argument("--out", type=Path, default=DATA / "danger")
    p.add_argument(
        "--horizon",
        type=float,
        default=dg.HORIZON,
        help=f"Only the {dg.HORIZON:g} s horizon qualifies for G3",
    )
    p.add_argument("--draws", type=int, default=1000)
    args = p.parse_args(argv)
    events, covered, lengths = build_labels()
    report = {
        "label_counts": {
            f"{s}/{k}": n for (s, k), n in Counter((e["source"], e["kind"]) for e in events).items()
        },
        "fights_with_play_by_play": len(covered),
        "attempts_total": sum(len(dg.attempt_times(events, f)) for f in covered),
        # play-by-play attempts are weak (no attacker, no video time); only founder marks and finishes are firmer
        "attempts_weak_pbp": sum(e["source"] == "pbp" and e["kind"] == "attempt" for e in events),
    }
    rows, dropped = load_windows(args.windows, covered, lengths)
    report["windows"] = {
        "used": len(rows),
        "dropped_no_labels": dropped,
        "fights": len({r["fight"] for r in rows}),
    }
    if args.horizon != dg.HORIZON:
        report["horizon"] = args.horizon
        report["g3_status"] = f"G3 requires a {dg.HORIZON:g} s horizon. This run is not a gate result."
    heads = None
    athletes = None
    if not rows:
        report["status"] = f"no windows at {args.windows}: perception output not available yet"
    else:
        try:
            athletes = validate_footage(rows)
        except (OSError, ValueError) as error:
            report["status"] = f"G3 withheld: {error}"
            report["windows"]["used"] = 0
    if athletes:
        if args.horizon == dg.HORIZON:
            report["g3"] = {
                proto: dg.g3(rows, events, athletes, proto, args.horizon, args.draws)
                for proto in ("fight", "fighter")
            }
        training = [r for r in rows if r.get("origin") != "audit"]
        fitted = dg.position_rows(training, dg.gates.holdout_sets(athletes), set())
        if fitted is None:
            report["status"] = "incomplete position folds or missing raw features; regenerate windows"
        heads = fit_gated_heads(
            fitted or [],
            [e for e in events if e["source"] == "person"],
            report.get("g3"),
            horizon=args.horizon,
        )
    stage = dg.DangerStage(heads, horizon=args.horizon)
    report["trained_heads"] = [k for k, h in stage.heads.items() if h]
    text = json.dumps(report, indent=1)
    publish(args.out, events, stage, text)
    print(text)
    return 0


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors

    with cli_errors(TypeError):
        sys.exit(main())
