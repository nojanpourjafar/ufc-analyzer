"""Annual walk-forward validation, refit and locked retrospective export."""

import json
from pathlib import Path

import numpy as np

from .inplay import METHODS, ROOT, WEIGHTS, beta, metrics, score, train
from .inplay_calibration import compare
from .inplay_history import dataset, hashes
from .model import _sigmoid


def save(file, obj):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    tmp.replace(file)


def hazard_features(row, rnd):
    return np.r_[row.c, abs(row.x[0]), abs(row.x[-1]), rnd - row.n, row.total - rnd]


def fit_timing(frame):
    # Conditional on a non-decision. The last scheduled round gets all residual mass.
    design = []
    target = []
    for r in frame[frame.m != 2].itertuples():
        for n in range(r.n + 1, min(r.finish + 1, r.total)):
            design.append(hazard_features(r, n))
            target.append(r.finish == n)
    return beta(np.array(design), target, 20) if design else None


def timing(w, row, p):
    rest = 1 - p["a_decision"] - p["b_decision"]
    out = {}
    for n in range(row.n + 1, row.total + 1):
        chance = 1 if n == row.total else float(_sigmoid(hazard_features(row, n) @ w))
        out[str(n)] = rest * chance
        rest *= 1 - chance
    return out


def experiment():
    d = dataset()
    report = {"sources": hashes(), "calibration_2025": compare(d)}
    losses = {}
    report["walk_forward"] = {}
    for year in map(str, range(2010, 2026)):
        past = d[d.date < year]
        validation = d[d.date.str.startswith(year)]
        if past.empty or validation.empty:
            continue
        weights = {}
        for k in (1, 5, 50, 200):
            coef = beta(np.stack(past.x), past.y, k)
            result = metrics(validation.y, _sigmoid(np.stack(validation.x) @ coef))
            if year in ("2024", "2025"):
                losses[k] = losses.get(k, 0) + result["loss"]
            weights[str(k)] = result
        if year in ("2024", "2025"):
            report[year] = weights
        report["walk_forward"][year] = {
            "train_rows": len(past),
            "test_rows": len(validation),
            "brier": {k: r["brier"] for k, r in weights.items()},
        }
        print(
            f"{year}  {len(past):>6,} train  {len(validation):>4} test  "
            f"Brier (L2 1/5/50/200)  " + "  ".join(f"{r['brier']:.4f}" for r in weights.values()),
            flush=True,
        )
    chosen = min(losses, key=losses.get)
    past = d[d.date < "2026"]
    w = train(past, chosen)
    w.update(cutoff="2026", l2=chosen, timing=fit_timing(past))
    report["training"] = {"fights": int((past.n == 1).sum()), "rows": len(past), "l2": chosen}
    out = d[d.date.str.startswith("2026")].copy()
    out["prob"] = [score(w, r.x, r.c) for r in out.itertuples()]
    if w["timing"]:
        out["finish_mass"] = [timing(w["timing"], r, r.prob) for r in out.itertuples()]
    report["2026"] = {}
    print(report["training"])
    for n, group in out.groupby("n"):
        m = metrics(group.y, [p["a"] for p in group.prob])
        observed = [r.prob[("a_" if r.y else "b_") + METHODS[r.m]] for r in group.itertuples()]
        m["method_loss"] = float(-np.log(np.maximum(observed, 1e-12)).mean())
        if w["timing"]:
            m["next_round_finish"] = metrics(
                (group.m != 2) & (group.finish == n + 1), [r[str(n + 1)] for r in group.finish_mass]
            )
        report["2026"][str(n)] = m
        print(n, m["n"], m["accuracy"], m["loss"])
    save(WEIGHTS, w)
    save(Path("inplay_report.json"), report)
    tmp = ROOT / "rounds.tmp"
    out.drop(columns=["x", "c", "finish"]).to_json(tmp, orient="records", double_precision=14)
    tmp.replace(ROOT / "rounds.json")
