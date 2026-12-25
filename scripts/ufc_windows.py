"""Turn cached tracks into per-window rows for training, labels and the danger stage.

    python -m scripts.ufc_windows [--model data/models/position/<version>] [--fight ID ...]

Reads only existing pose caches (no decoding, no inference). Writes data/windows/<fight>.jsonl, one row per
3 s window inside the live intervals: round, clock, contact share, symmetric features, the founder's label
when one exists, and, given --model, position/control probabilities. With --model it also writes
data/danger/windows.jsonl for scripts.ufc_danger. A fight whose cache is missing or stale is listed with
the command that rebuilds it.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ufc_feedback import grid
from ufc_analyzer.vision import contact_features as cf
from ufc_analyzer.vision import labels as label_log
from ufc_analyzer.vision import pipeline
from ufc_analyzer.vision.danger import write_atomic
from ufc_analyzer.vision.dataset import INDEX, load_index
from ufc_analyzer.vision.pose import DEFAULT_MODEL
from ufc_analyzer.vision.position_model import POSITIONS, Matrix, PositionModel, read_labels

DATA = Path(__file__).resolve().parent.parent / "data"
ROUND_SECONDS = 300.0  # shortcut: every bout round is five minutes, add a per-fight length for other formats


def load_tracks(item, pose=DEFAULT_MODEL):
    """Cached Tracks for an indexed fight, or None when no cache exists for the current tracker version.

    The path and key come from the pipeline itself, so a TRACKER_VERSION bump makes old files unreadable.
    """
    live = item.get("live")
    try:
        _, _, rows = pipeline._cache(
            item["sha256"],
            pose,
            None,
            item["boxes"],
            live=live,
            boxes_at=item["boxes_at"] if "boxes_at" in item else live[0][0] + 3 if live else 0,
        )
    except (ValueError, KeyError, FileNotFoundError):
        return None
    return None if rows is None else [pipeline._unpack(r) for r in rows]


class Tracked(dict):
    """fight id -> tracks (None when uncached); .shas holds the footage hash each fight was read with."""

    shas: dict


def load_all(index, pose=DEFAULT_MODEL):
    items = load_index(index)
    out = Tracked({i["fight_id"]: load_tracks(i, pose) for i in items})
    out.shas = {i["fight_id"]: i.get("sha256") for i in items}
    return out


def clock_of(live, length=ROUND_SECONDS):
    """t (video seconds) -> (round, seconds into the round), counting only live time; None outside it."""

    def at(t):
        done = 0.0
        for start, end in live:
            if start <= t < end:
                elapsed = done + t - start
                return int(elapsed // length) + 1, elapsed % length
            done += end - start
        return None

    return at


def fight_rows(item, tracks, labels=(), model=None):
    """One row per window of the 3 s grid. Windows without cached samples keep has_data False."""
    at = clock_of(item["live"])
    by_window = {(r["fight"], r["t0"], r["t1"]): r for r in labels}
    rows = []
    for w in grid([item]):
        shared, a, b, has = cf.window_features(tracks, w["t1"])
        rc = at(w["t0"])
        row = {
            "fight": w["fight"],
            "t0": w["t0"],
            "t1": w["t1"],
            "round": rc[0] if rc else None,
            "clock": rc[1] + w["t1"] - w["t0"] if rc else None,  # at the window end
            "has_data": has,
            "contact": float(shared[0]),
            "shared": shared.tolist(),
            "a": a.tolist(),
            "b": b.tolist(),
        }
        if item.get("sha256"):
            row["sha256"] = item["sha256"]  # lets later readers refuse marks made on other footage
        if lab := by_window.get((w["fight"], w["t0"], w["t1"])):
            row |= {
                "key": lab["key"],
                "position": lab["position"],
                "control": lab.get("control"),
                "origin": lab["origin"],
            }
        rows.append(row)
    if model is not None and rows:
        m = Matrix.from_rows(rows)
        pp, cp = model.position_probs(m), model.control_probs(m) if model.control is not None else None
        for i, r in enumerate(rows):
            if r["has_data"]:
                r["position_probs"] = dict(zip(POSITIONS, pp[i].tolist()))
                r["control_probs"] = cp[i].tolist() if cp is not None else [0.0, 0.0, 1.0]
    return rows


def current_labels(labels, shas):
    """Split labels into those made on the indexed footage and those whose recorded hash names other footage.

    A label without a recorded hash predates hashing and is kept. So is a label whose fight the index no
    longer lists: absent is not replaced, so callers report it with missing_fights instead.
    """
    kept = [
        r for r in labels if r["fight"] not in shas or r.get("sha256", shas[r["fight"]]) == shas[r["fight"]]
    ]
    return kept, len(labels) - len(kept)


def indexed_labels(path, shas, frozen=()):
    """Pick the latest matching answer per key and flag replaced footage even on unanswered audits."""
    live = read_labels(path, require_window=True, latest_only=False)
    kept, skipped = current_labels(live, shas)
    if skipped:
        print(f"skipped {skipped} labels made on different footage than the index now holds")

    def audits(rows):
        return {(r["fight"], r["key"]) for r in rows if r["origin"] == "audit"}

    lost = audits(live) - audits(kept) if skipped else set()
    replaced = {fight for fight, _ in lost}
    replaced.update(w["fight"] for w in frozen if w["fight"] in shas and w.get("sha256") != shas[w["fight"]])
    return list(label_log.latest(kept).values()), sorted(replaced)


def missing_fights(labels, shas):
    """Fights that have labels but no index entry: the audit is incomplete, never a pass."""
    return sorted({r["fight"] for r in labels} - shas.keys())


def audit_labels(path, shas):
    """Check the full frozen audit, including fights with no answers yet."""
    audit = Path(path).with_name("audit.json")
    frozen = json.loads(audit.read_text())["windows"] if audit.exists() else []
    labels, replaced = indexed_labels(path, shas or {}, frozen)
    held = {(w["fight"], w.get("t0"), w.get("t1")) for w in frozen}
    labels = [r for r in labels if r["origin"] == "audit" or (r["fight"], r["t0"], r["t1"]) not in held]
    gone = missing_fights(labels + frozen, shas) if shas is not None else []
    return labels, replaced, gone


def audit_hash(path):
    """Identify the frozen windows, or None when there are none."""
    path = Path(path)
    windows = json.loads(path.read_text())["windows"] if path.exists() else []
    return hashlib.sha256(json.dumps(windows, sort_keys=True).encode()).hexdigest() if windows else None


def jsonl(rows):
    return "".join(json.dumps(r) + "\n" for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--index", type=Path, default=INDEX)
    ap.add_argument("--labels", type=Path, default=DATA / "labels" / "contact.jsonl")
    ap.add_argument("--pose", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--model", type=Path, help="trained position model folder; adds probabilities")
    ap.add_argument("--out", type=Path, default=DATA)
    ap.add_argument(
        "--fight",
        nargs="*",
        help="only these fight IDs; their rows replace theirs in the danger feed, other fights' rows are kept",
    )
    args = ap.parse_args(argv)
    if not args.index.exists():
        raise SystemExit(
            f"{args.index} is missing: it indexes your own footage, which the repo does not ship "
            '(add it with python -m scripts.ufc_fightvision add; see INPLAY.md "Fight vision")'
        )
    folds = args.model / "folds" if args.model else None
    try:
        items = load_index(args.index)
    except ValueError as error:
        raise SystemExit(f"{args.index} is not a valid footage index: {error}")
    shas = {i["fight_id"]: i.get("sha256") for i in items}
    unknown = set(args.fight or ()) - shas.keys()
    if unknown:
        print(f"requested fights missing from the index: {', '.join(sorted(unknown))}")
        return 1
    labels, replaced, gone = audit_labels(args.labels, shas)
    if replaced:
        print(f"audit windows lost to replaced footage: {', '.join(replaced)}")
    if gone:
        print(f"labels kept, but these fights are missing from the index: {', '.join(gone)}")
    (args.out / "windows").mkdir(parents=True, exist_ok=True)
    stale, danger = [], []
    for item in items:
        fight = item["fight_id"]
        if args.fight and fight not in args.fight:
            continue
        tracks = load_tracks(item, args.pose) if item.get("boxes") and item.get("live") else None
        if tracks is None:
            stale.append(fight)
            continue
        model = None
        if folds is not None:  # only a model that never saw this fight or its fighters may read it
            if not (folds / fight / "model.json").exists():
                print(f"no out-of-fold model for {fight}: exporting raw features")
            else:
                model = PositionModel.load(folds / fight)
        rows = fight_rows(item, tracks, [r for r in labels if r["fight"] == fight], model)
        if model is not None:
            rows = [r | {"position_version": args.model.name} for r in rows]
        target = (args.out / "windows" / f"{fight}.jsonl").resolve()
        if target.parent != (args.out / "windows").resolve():
            raise SystemExit(f"fight id {fight!r} would write outside {args.out}")
        write_atomic(target, jsonl(rows))
        if folds is not None:
            for r in rows:
                if r["round"] is not None:
                    window = r | {"t": r["t1"]}
                    if r.get("origin") == "audit":
                        del window["position"], window["control"]
                    danger.append(window)
        print(f"{fight}: {len(rows)} windows, {sum(r['has_data'] for r in rows)} with samples")
    incomplete = stale or gone or replaced
    if folds is not None and incomplete:
        print("incomplete export: the danger feed was left as it was")
    elif folds is not None:
        (args.out / "danger").mkdir(exist_ok=True)
        feed = args.out / "danger" / "windows.jsonl"
        if args.fight and feed.exists():  # a partial run replaces only its own fights
            done = {r["fight"] for r in danger} | set(args.fight)
            old = [json.loads(line) for line in feed.read_text().splitlines() if line.strip()]
            danger = [r for r in old if r["fight"] not in done] + danger
        write_atomic(feed, jsonl(danger))
        print(f"danger feed: {len(danger)} rows")
    for fight in stale:
        print(f"no current cache for {fight}: python -m scripts.ufc_fightvision cache {fight}")
    return 1 if incomplete else 0


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors

    with cli_errors():
        raise SystemExit(main())
