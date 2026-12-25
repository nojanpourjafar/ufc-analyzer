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

from scripts import ufc_feedback as feedback
from scripts.ufc_windows import audit_labels, clock_of
from ufc_analyzer.market import name_key
from ufc_analyzer.vision import danger as dg
from ufc_analyzer.vision.dataset import load_index

DATA = Path(__file__).resolve().parent.parent / "data"


def indexed_answers(data, lengths):
    path = data / "index_feedback.jsonl"
    if not path.exists():
        return
    items = load_index(data / "videos" / "index.json")
    with path.open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        for item in items:
            fight, sha = item["fight_id"], item["sha256"]
            log = feedback._events(stream, fight, Path(item["path"]).name, sha)
            marks = feedback._active(r for r in log if r["source"] == "person")
            latest = {
                r["t"]: r
                for r in marks
                if r["repeat"] is None
                and r.get("origin") != "audit"
                and r["label"] in ("possible", "attempt", "false alarm")
            }
            length = lengths.get(fight, dg.ROUND_SECONDS)
            at = clock_of(item.get("live") or [], length)
            for t, mark in latest.items():
                if mark["label"] != "possible" and (rc := at(t)):
                    yield {
                        "fight": fight,
                        "sha256": sha,
                        "kind": "attempt" if mark["label"] == "attempt" else "false_alarm",
                        "source": "person",
                        "axis": "active",
                        "t": dg.active(*rc, length),
                        "attacker": mark["fighter"],
                        "sub_type": mark.get("type"),
                    }


def build_labels(data=None):
    """Individual indexed marks do not certify review of an entire fight."""
    if data is None:
        data = DATA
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
        with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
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
    events.extend(indexed_answers(data, lengths))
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


def validate_footage(rows, attempts=()):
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
    fights = {r["fight"] for r in rows}
    for e in attempts:
        if e["fight"] not in fights or shas.get(e["fight"]) != e["sha256"]:
            raise ValueError(f"{e['fight']}: confirmed attempt without matching footage windows")
    # Unanswered frozen windows have no origin in the export.
    audit = DATA / "labels" / "audit.json"
    if audit.exists():
        frozen = {(w["fight"], w["t0"], w["t1"]) for w in json.loads(audit.read_text())["windows"]}
        if not frozen:
            raise ValueError("empty frozen audit")
        for r in rows:
            if (r["fight"], r.get("t0"), r.get("t1")) in frozen:
                r["origin"] = "audit"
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
    counts = Counter(e["source"] for f in covered for e in dg.attempt_events(events, f))
    report = {
        "label_counts": {
            f"{s}/{k}": n for (s, k), n in Counter((e["source"], e["kind"]) for e in events).items()
        },
        "fights_with_play_by_play": len(covered),
        "attempts_total": sum(counts.values()),
        "attempts_by_source": {s: counts[s] for s in dg.SOURCES},
        "attempts_weak_pbp": counts["pbp"],
    }
    rows, dropped = load_windows(args.windows, covered, lengths)
    confirmed = [e for e in events if e["source"] == "person" and e["kind"] == "attempt"]
    report["attempts_withheld_no_review"] = sum(e["fight"] not in covered for e in confirmed)
    if dropped or report["attempts_withheld_no_review"]:
        report["coverage_note"] = (
            "Fights without play-by-play withheld: no explicit full-fight review marker."
        )
    report["windows"] = {
        "used": len(rows),
        "dropped_no_labels": dropped,
        "fights": len({r["fight"] for r in rows}),
    }
    if args.horizon != dg.HORIZON:
        report["horizon"] = args.horizon
        report["g3_status"] = f"G3 requires a {dg.HORIZON:g} s horizon. This run is not a gate result."
    versions = {r.get("position_version") for r in rows}
    report["position_version"] = versions.pop() if len(versions) == 1 else None
    heads = None
    athletes = None
    if not rows:
        report["status"] = report.get(
            "coverage_note", f"no windows at {args.windows}: perception output not available yet"
        )
    else:
        try:
            athletes = validate_footage(rows, [e for e in confirmed if e["fight"] in covered])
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
