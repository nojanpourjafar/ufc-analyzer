"""Train and score the contact position/control model from cached tracks and founder labels.

    python -m scripts.ufc_train_position [--version NAME]

Writes data/models/position/<version>/ (model.json, model_card.md, report.json). Gate results are
withheld, with the missing pilot minimums listed, until enough labels exist.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from ufc_analyzer.vision import contact_features as cf
from ufc_analyzer.vision import gates
from ufc_analyzer.vision.position_model import (
    CONTROLS,
    POSITIONS,
    Matrix,
    PositionModel,
    data_hash,
    read_labels,
)

ROOT = Path(__file__).resolve().parent.parent / "data"
SEED = 20261218
C = 1.0


def build(labels, tracks_dir):
    """Features per labeled window from cached tracks (a pickled list of Tracks per fight)."""
    cache, rows, parts, missing = {}, [], [], set()
    for row in labels:
        fight = row["fight"]
        path = Path(tracks_dir) / f"{fight}.pkl"
        if fight not in cache:
            cache[fight] = pickle.loads(path.read_bytes()) if path.exists() else None  # local cache we wrote
        if cache[fight] is None:
            missing.add(fight)
            continue
        shared, a, b, has = cf.window_features(cache[fight], row["t1"])
        rows.append(row)
        parts.append((shared, a, b, has))
    if not rows:
        return rows, None, sorted(missing)
    m = Matrix(*(np.array(x) for x in zip(*parts)))
    return rows, m, sorted(missing)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=ROOT / "labels" / "contact.jsonl")
    ap.add_argument("--tracks", default=ROOT / "cache" / "tracks")
    ap.add_argument("--videos", default=ROOT / "videos" / "index.json")
    ap.add_argument("--out", default=ROOT / "models" / "position")
    ap.add_argument("--draws", type=int, default=1000)
    args = ap.parse_args(argv)

    index = json.loads(Path(args.videos).read_text())
    athletes = {e["fight_id"]: e["athlete_ids"] for e in index}
    labels = [r for r in read_labels(args.labels) if r["fight"] in athletes]
    rows, m, missing = build(labels, args.tracks)
    report = {
        "labels": len(labels),
        "usable": len(rows),
        "fights_without_tracks": missing,
        "seed": SEED,
        "c": C,
    }
    short, supported = gates.pilot_minimums(rows)
    report["missing_minimums"] = short
    if m is None or short:
        print("Gate results withheld. Missing pilot minimums:")
        print("\n".join(f"  - {s}" for s in short) or "  - no usable labeled windows")
        if missing:
            print("  - no cached tracks for fights:", ", ".join(missing))
        return 1
    digest = data_hash(m, rows)
    version = f"lr-{digest[:8]}"
    folder = Path(args.out) / version
    report["version"], report["supported_classes"] = version, supported
    athletes = {f: athletes[f] for f in {r["fight"] for r in rows}}
    report["protocols"] = {}
    for protocol in ("fight", "fighter"):
        pred = gates.cross_predict(rows, m, athletes, protocol, C, SEED)
        score = gates.score_protocol(rows, pred, supported, args.draws, SEED)
        report["protocols"][protocol] = score | {"g1_contact": gates.g1_contact(score)}
    exits = Path(args.labels).parent / "exits.json"
    report["g1_identity"] = (
        gates.g1_identity(json.loads(exits.read_text())) if exits.exists() else "unresolved: no exit checks"
    )
    position = [r["position"] for r in rows]
    control = [r["control"] if r["control"] in CONTROLS else None for r in rows]
    model = PositionModel(C, SEED).fit(m, position, control)
    by_fight = [
        (
            [i for i, r in enumerate(rows) if r["fight"] != f],
            [i for i, r in enumerate(rows) if r["fight"] == f],
        )
        for f in athletes
    ]
    model.threshold = gates._inner_threshold(m, position, control, by_fight, C, SEED)
    model.save(folder, {"classes": POSITIONS, "features": [cf.SHARED, cf.FIGHTER]}, digest)
    (folder / "report.json").write_text(json.dumps(report, indent=1, default=float))
    (folder / "model_card.md").write_text(
        f"# Position and control model {version}\n\nRegularized logistic regression on symmetric geometry, motion and "
        f"pose-fragment features of a trailing {cf.WINDOW_SECONDS:g} s window. Trained on {len(rows)} founder-labeled "
        f"windows from {len(athletes)} fights; seed {SEED}; data hash {digest}.\n\nScored leave-one-fight-out and "
        "leave-out-all-fights-sharing-a-fighter on frozen audit windows only. Scores: report.json. "
        "A pass covers these fights, not new cameras or lighting.\n"
    )
    print(f"wrote {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
