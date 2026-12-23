"""Train and score the contact position/control model from the pose cache and founder labels.

    python -m scripts.ufc_train_position [--version NAME]

Writes data/models/position/<version>/ (model.json, model_card.md, report.json). Gate results are
withheld, with the missing pilot minimums listed, until enough labels exist.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ufc_feedback import LOCK, locked_file
from scripts.ufc_windows import audit_hash, audit_labels, load_all
from ufc_analyzer.vision import agreement, gates, pipeline
from ufc_analyzer.vision import contact_features as cf
from ufc_analyzer.vision.danger import write_atomic
from ufc_analyzer.vision.dataset import INDEX
from ufc_analyzer.vision.exits import read_exits
from ufc_analyzer.vision.position_model import (
    CONTROLS,
    POSITIONS,
    Matrix,
    PositionModel,
    data_hash,
)

CONTAINMENT = Path(gates.__file__).with_name("containment.json")
ROOT = Path(__file__).resolve().parent.parent / "data"
SEED = 20261218
C = 1.0


def build(labels, tracks):
    """Features per labeled window from the cached tracks of each fight (None when the cache is missing)."""
    rows, parts, missing = [], [], set()
    for row in labels:
        if tracks.get(row["fight"]) is None:
            missing.add(row["fight"])
            continue
        rows.append(row)
        parts.append(cf.window_features(tracks[row["fight"]], row["t1"]))
    if not rows:
        return rows, None, sorted(missing)
    m = Matrix(*(np.array(x) for x in zip(*parts)))
    return rows, m, sorted(missing)


def backup(path):
    """Copy a label file to <name>.<date> beside a backups folder once per day, before anything reads it."""
    path = Path(path)
    if path.exists():
        folder = path.parent / "backups"
        folder.mkdir(exist_ok=True)
        target = folder / f"{path.stem}-{date.today():%Y%m%d}{path.suffix}"
        # the same exclusive lock the label writers hold, so a concurrent append is never half copied
        with LOCK, locked_file(path) as src:
            if target.exists():
                return
            # stage then rename, so an interrupted copy leaves no half file that blocks the day's backup
            fd, staged = tempfile.mkstemp(dir=folder, prefix=".partial-")
            try:
                with os.fdopen(fd, "wb") as out:
                    src.seek(0)
                    shutil.copyfileobj(src, out)
                    out.flush()
                    os.fsync(out.fileno())
                shutil.copystat(path, staged)
                os.replace(staged, target)
            finally:
                Path(staged).unlink(missing_ok=True)


def fold_threshold(m, position, control, rows, train):
    """Control threshold from leave-one-fight-out inside `train` (row indices); audit rows never reach it."""
    train = [i for i in train if rows[i]["origin"] != "audit"]
    fights = sorted({rows[i]["fight"] for i in train})
    inner = [
        ([i for i in train if rows[i]["fight"] != f], [i for i in train if rows[i]["fight"] == f])
        for f in fights
    ]
    inner = [(a, b) for a, b in inner if len({position[i] for i in a}) > 1]
    return gates._inner_threshold(m, position, control, inner, C, SEED) if inner else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=ROOT / "labels" / "contact.jsonl")
    ap.add_argument("--videos", default=INDEX)
    ap.add_argument("--out", default=ROOT / "models" / "position")
    ap.add_argument("--draws", type=int, default=1000)
    args = ap.parse_args(argv)

    if not Path(args.videos).exists():
        raise SystemExit(
            f"{args.videos} is missing: it indexes your own footage, which the repo does not ship "
            '(see INPLAY.md "Fight vision" to create it)'
        )
    try:
        index = json.loads(Path(args.videos).read_text())
        athletes = {e["fight_id"]: e["athlete_ids"] for e in index}
    except (ValueError, TypeError, KeyError) as error:
        raise SystemExit(f"{args.videos} is not a valid footage index: {error!r}")
    backup(args.labels)
    audit = Path(args.labels).with_name("audit.json")
    backup(audit)
    try:
        tracks = load_all(args.videos)
    except ValueError as error:
        raise SystemExit(f"{args.videos} is not a valid footage index: {error}")
    labels, replaced, gone = audit_labels(args.labels, getattr(tracks, "shas", None))
    if audit.exists():
        frozen = {(w["id"], w["fight"], w["t0"], w["t1"]) for w in json.loads(audit.read_text())["windows"]}
        labels = [
            r for r in labels if r["origin"] != "audit" or (r["key"], r["fight"], r["t0"], r["t1"]) in frozen
        ]
    rows, m, missing = build(labels, tracks)
    report = {
        "labels": len(labels),
        "usable": len(rows),
        "fights_without_tracks": missing,
        "seed": SEED,
        "c": C,
    }
    short, supported = gates.pilot_minimums(rows)
    if any(r["origin"] == "audit" and r["fight"] in missing for r in labels):
        short.append("missing tracks for audit windows")
    if replaced:
        short.append("audit windows lost to replaced footage: " + ", ".join(replaced))
        report["fights_with_replaced_audit_footage"] = replaced
    if gone:  # absent footage is an incomplete audit, not a smaller one
        short.append("labeled or frozen audit fights missing from the index: " + ", ".join(gone))
        report["fights_missing_from_index"] = gone
    report["missing_minimums"] = short
    report["label_consistency"] = consistency = agreement.consistency(agreement.read_rows(args.labels))
    print("\n".join(agreement.lines(consistency)))

    def withhold():
        Path(args.out).mkdir(parents=True, exist_ok=True)  # the accuracy page shows these counts
        write_atomic(Path(args.out) / "pilot.json", json.dumps(report, indent=1))
        print(
            "Gate results withheld. Missing pilot minimums:"
            if "protocols" not in report
            else "Gate results withheld. Incomplete holdout:"
        )
        print("\n".join(f"  - {s}" for s in short) or "  - no usable labeled windows")
        if missing:
            print("  - no cached tracks for fights:", ", ".join(missing))
        return 1

    if m is None or short:
        return withhold()
    digest = data_hash(m, rows)
    version = f"lr-{digest[:8]}"
    folder = Path(args.out) / version
    report["version"], report["supported_classes"] = version, supported
    athletes = {f: athletes[f] for f in {r["fight"] for r in rows}}
    report["tracker_version"] = pipeline.TRACKER_VERSION
    report["audit"] = audit_hash(audit)
    report["footage"] = {f: getattr(tracks, "shas", {}).get(f) for f in sorted(athletes)}
    report["protocols"] = {}
    for protocol in ("fight", "fighter"):
        pred = gates.cross_predict(rows, m, athletes, protocol, C, SEED)
        score = gates.score_protocol(rows, pred, supported, args.draws, SEED)
        report["protocols"][protocol] = score | {"g1_contact": gates.g1_contact(score)}
        if score["missing"]:
            short.extend(f"{protocol}: {reason}" for reason in score["missing"])
            return withhold()
    report["containment_measured"] = json.loads(CONTAINMENT.read_text())
    exits = Path(args.labels).parent / "exits.json"
    report["g1_identity"] = (
        gates.g1_identity(read_exits(exits, tracks)) if exits.exists() else "unresolved: no exit checks"
    )
    position = [r["position"] for r in rows]
    control = [r["control"] if r["control"] in CONTROLS else None for r in rows]
    config = {"classes": POSITIONS, "features": [cf.SHARED, cf.FIGHTER]}
    proposals = [i for i, r in enumerate(rows) if r["origin"] == "proposal" and m.has_data[i]]

    def save_model(train, target):
        model = PositionModel(C, SEED).fit(
            m.take(train), [position[i] for i in train], [control[i] for i in train]
        )
        model.threshold = fold_threshold(m, position, control, rows, train)
        model.save(target, config | {"training_fights": sorted({rows[i]["fight"] for i in train})}, digest)

    save_model(proposals, folder)
    sharing = gates.holdout_sets(athletes)
    for fight in athletes:
        train = [i for i in proposals if rows[i]["fight"] not in sharing[fight]]
        if len({position[i] for i in train}) >= 2:
            save_model(train, folder / "folds" / fight)
    report["shipped_model"] = {
        "fit_on": "non-audit proposals only",
        "threshold_from": "leave-one-fight-out inside non-audit windows",
        "never_score_on_audit": True,
        "folds": "folds/<fight>: out-of-fold models for the danger feed",
    }
    write_atomic(folder / "report.json", json.dumps(report, indent=1, default=float))
    write_atomic(
        folder / "model_card.md",
        f"# Position and control model {version}\n\nRegularized logistic regression on symmetric geometry, motion and "
        f"pose-fragment features of a trailing {cf.WINDOW_SECONDS:g} s window. Trained on {len(proposals)} "
        f"non-audit proposals; seed {SEED}; data hash {digest}.\n\nScored leave-one-fight-out and "
        "leave-out-all-fights-sharing-a-fighter on frozen audit windows only. Scores come from "
        "out-of-fold predictions. Scores: report.json. "
        "A pass covers these fights, not new cameras or lighting.\n",
    )
    print(f"wrote {folder}")
    return 0


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors

    with cli_errors():
        raise SystemExit(main())
