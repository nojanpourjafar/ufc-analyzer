"""Score the fight-state stage on the round model's date split (train before 2026, test 2026).

    python -m scripts.ufc_fight_state [--out data/fight_state_report.json]

The stage is replayed fight by fight through StateModel and compared with the round model on the SAME
fights. Video is an ablation slot that reads "not available" until the perception model is trained.
Pre-fight history, round stats and the clock are the only inputs.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ufc_analyzer.inplay import METHODS, metrics, score
from ufc_analyzer.inplay_history import dataset
from ufc_analyzer.model import _sigmoid
from ufc_analyzer.vision import fight_state as fs
from ufc_analyzer.vision.types import Danger, Frame, Perception

CUTOFF = "2026"


def run():
    d = dataset()
    train, test = d[d.date < CUTOFF], d[d.date >= CUTOFF]
    w = fs.load_weights()
    if w is None or w.get("cutoff") != CUTOFF:
        raise SystemExit("inplay_weights.json missing or not trained before the test year")
    state_p, round_p, elo_p, loss, ys = [], [], [], [], []
    drift = 0.0
    for _, rows in test.groupby(["date", "a", "b"], sort=False):
        rows = rows.sort_values("n")
        for r, (state, method) in zip(rows.itertuples(), replay(w, rows)):
            direct = score(w, r.x, r.c)
            drift = max(drift, abs(state.win[0] - direct["a"]))
            ys.append(r.y)
            state_p.append(state.win[0])
            round_p.append(direct["a"])
            elo_p.append(float(_sigmoid(r.x[0] * np.log(10) / 400)))
            side = "a_" if r.y else "b_"
            loss.append(-np.log(max(method[side + METHODS[r.m]], 1e-12)))
    y = np.array(ys)
    return {
        "split": {"train_rows": len(train), "test_rows": len(test), "test_fights": int((test.n == 1).sum())},
        "state": metrics(y, state_p),
        "round_model": metrics(y, round_p),
        "elo_only": metrics(y, elo_p),
        "state_method_log_loss": float(np.mean(loss)),
        "paired_brier_state_minus_round": float(
            np.mean((np.array(state_p) - y) ** 2 - (np.array(round_p) - y) ** 2)
        ),
        "max_abs_diff_vs_round_model": drift,
        "ablation": {
            "with_video": "not available: perception model not trained (G4 needs it to improve unseen fights)"
        },
    }


def replay(w, rows):
    # one state after each completed round, as the live stage would see it
    first = rows.iloc[0]
    a, b = (first.c[1:7] + first.x[:6]) / 2, (first.c[1:7] - first.x[:6]) / 2
    model = fs.StateModel(w)
    model.start(a, b, first.total)
    for r in rows.itertuples():
        model.complete_round(np.asarray(r.x[6:13]))
        frame = Frame(0.0, np.zeros((1, 1, 3)), r.n + 1, 0.0)
        pc = Perception(0.0, "unknown", 0.0, None, ({}, {}))
        yield model.update(frame, pc, Danger(0, 60, None, None, None)), dict(model.method)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fight_state_report.json")
    report = run()
    Path(ap.parse_args().out).write_text(json.dumps(report, indent=2) + "\n")
    for k in ("state", "round_model", "elo_only"):
        m = report[k]
        print(f"{k:12} n={m['n']} acc={m['accuracy']:.4f} brier={m['brier']:.4f} loss={m['loss']:.4f}")
    print({k: report[k] for k in report if k not in ("state", "round_model", "elo_only")})
