"""Annual walk-forward validation, refit and locked retrospective export."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import inplay_history
from . import inplay_prefight as prefight
from . import inplay_rounds as rounds
from .data import load_tables
from .inplay import (
    COMBINED_NAMES,
    JUDGE_NAMES,
    METHODS,
    ROOT,
    VERSION,
    WEIGHTS,
    WIN_NAMES,
    beta,
    metrics,
    score,
    train,
)
from .inplay_calibration import compare
from .inplay_history import dataset, hashes
from .model import _sigmoid

COMBINED_L2 = 50  # fixed with the feature set on the 2010-2021 years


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


def with_combined(d):
    """dataset() rows plus `r` (round detail) and `pre` (pre-fight logit, None without a forecast)."""
    tables = load_tables()
    logits = prefight.prefight_logits(tables["fights"], tables["fight_stats"], tables["fighters"])
    table = rounds.round_table(pd.read_csv(inplay_history.ROOT / "ufc_fight_stats.csv"))
    out = rounds.attach(prefight.attach(d, tables["fights"], logits), table)
    out["pre"] = out.pre.astype(object).where(out.pre_status == "forecast", None)
    return out


def combined_head(past):
    """Winner and scorecard weights for the combined model, from with_combined() rows."""
    past = past[past.r.notna() & past.pre.notna()]
    judge = rounds.judge_weights(past)
    x = [rounds.combined_x(v.x, v.r, v.total, v.pre, judge) for v in past.itertuples()]
    return {
        "features": list(COMBINED_NAMES),
        "judge_features": list(JUDGE_NAMES),
        "judge": judge,
        "l2": COMBINED_L2,
        "win": beta(np.stack(x), past.y, COMBINED_L2),
    }


def forecasts(w, out, probs):
    """rounds.json rows for one set of winner probabilities."""
    out = out.assign(prob=probs)
    if w["timing"]:
        out["finish_mass"] = [timing(w["timing"], r, r.prob) for r in out.itertuples()]
    return out


def write_rows(name, out):
    tmp = ROOT / (name + ".tmp")
    out.drop(columns=["x", "c", "finish"]).to_json(tmp, orient="records", double_precision=14)
    tmp.replace(ROOT / name)


def experiment():
    d = dataset()
    wide = with_combined(d)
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
    w.update(version=VERSION, features=list(WIN_NAMES), cutoff="2026", l2=chosen, timing=fit_timing(past))
    w["combined"] = combined_head(wide[wide.date < "2026"])
    report["training"] = {"fights": int((past.n == 1).sum()), "rows": len(past), "l2": chosen}
    test = d[d.date.str.startswith("2026")]
    # The earlier model's forecasts, kept for the experiments published with it.
    earlier = forecasts(w, test, [score(w, r.x, r.c) for r in test.itertuples()])
    scored = [
        rounds.winner(w, r.x, r.c, r.r, r.total, r.pre)
        for r in wide[wide.date.str.startswith("2026")].itertuples()
    ]
    out = forecasts(w, test, [p for p, _ in scored])
    out["model"] = [info["winner"] for _, info in scored]
    report["model"] = out.model.value_counts().to_dict()
    report["2026"] = {}
    print(report["training"], report["model"])
    for n, group in out.groupby("n"):
        m = metrics(group.y, [p["a"] for p in group.prob])
        m["earlier_brier"] = metrics(group.y, [p["a"] for p in earlier.prob[group.index]])["brier"]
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
    write_rows("rounds_v1.json", earlier)
    write_rows("rounds.json", out)
