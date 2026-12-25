"""Score the fight-state stage on the round model's date split (train before 2026, test 2026).

    python -m scripts.ufc_fight_state [--out data/fight_state_report.json]

Also fits the stats in-round model (play-by-play events with their clock, no video) on fights before 2026,
chooses its ridge penalty by event-date cross-validation, saves data/inround_weights.json
and scores 2026 against the round model every 60 active seconds.

The stage is replayed fight by fight through StateModel and compared with the round model on the SAME
fights. Video is an ablation slot that reads "not available" until the perception model is trained.
Pre-fight history, round stats and the clock are the only inputs.
"""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer import inplay_rounds as detail
from ufc_analyzer.inplay import METHODS, metrics
from ufc_analyzer.inplay import beta as win_weights
from ufc_analyzer.inplay_data import db, match
from ufc_analyzer.inplay_history import FILES, ROOT, dataset, history, round_index
from ufc_analyzer.inplay_training import combined_head, with_combined
from ufc_analyzer.model import _sigmoid
from ufc_analyzer.vision import fight_state as fs
from ufc_analyzer.vision.types import Danger, Frame, Perception

CUTOFF = "2026"
ROUND = 300
STEP = 60
LAMBDAS = (1, 10, 100, 1000, 10000)


def run():
    gone = [f for f in FILES if not (ROOT / f).exists()]
    if gone:
        raise SystemExit(
            f"{ROOT / gone[0]} is missing: python scripts/ufc_inplay.py fetch, then python scripts/ufc_inplay.py train"
        )
    d = with_combined(dataset())
    train, test = d[d.date < CUTOFF], d[d.date >= CUTOFF]
    w = fs.load_weights()
    if w is None or w.get("cutoff") != CUTOFF:
        raise SystemExit(
            f"{fs.WEIGHTS} is missing or not trained before {CUTOFF}: python scripts/ufc_inplay.py train"
        )
    state_p, round_p, elo_p, loss, ys = [], [], [], [], []
    drift = 0.0
    for _, rows in test.groupby(["date", "a", "b"], sort=False):
        rows = rows.sort_values("n")
        for r, (state, method) in zip(rows.itertuples(), replay(w, rows)):
            direct, _ = detail.winner(w, r.x, r.c, r.r, r.total, r.pre)
            drift = max(drift, abs(state.win[0] - direct["a"]))
            ys.append(r.y)
            state_p.append(state.win[0])
            round_p.append(direct["a"])
            elo_p.append(float(_sigmoid(r.x[0] * np.log(10) / 400)))
            side = "a_" if r.y else "b_"
            loss.append(-np.log(max(method[side + METHODS[r.m]], 1e-12)))
    y = np.array(ys)
    in_round_report, weights = in_round(w, train)
    report = {
        "split": {"train_rows": len(train), "test_rows": len(test), "test_fights": int((test.n == 1).sum())},
        "state": metrics(y, state_p),
        "round_model": metrics(y, round_p),
        "elo_only": metrics(y, elo_p),
        "state_method_log_loss": float(np.mean(loss)),
        "paired_brier_state_minus_round": float(
            np.mean((np.array(state_p) - y) ** 2 - (np.array(round_p) - y) ** 2)
        ),
        "max_abs_diff_vs_round_model": drift,
        "in_round": in_round_report,
        "ablation": {
            "with_video": "not available: perception model not trained (G4 needs it to improve unseen fights)"
        },
    }
    return report, weights


def samples(w, train):
    """One row per fight per STEP active seconds: round-model logit, event inputs (up to that second), outcome."""
    folds = {day: i % 5 for i, day in enumerate(train.date.unique())}
    split = train.date.map(folds)
    # Only the winner head feeds the in-round layer. Hold out every round on the same date.
    oof = {}
    for fold in range(5):
        past = train[split != fold]
        head = {"win": win_weights(np.stack(past.x), past.y, w["l2"])}
        if "combined" in w:
            head["combined"] = combined_head(past)
        oof[fold] = w | head
    wide = {}
    if "combined" in w:  # every year's round detail and pre-fight logit; train stops before the scored one
        wide = {(r.date, r.a, r.b, r.n): (r.r, r.pre) for r in with_combined(dataset()).itertuples()}
    index, rows = round_index(), []
    with closing(db()) as c:
        for f, total, _, a, b in history():
            day = f.date.date().isoformat()
            try:
                _, items = match(c, day, f.fighter_a, f.fighter_b)
            except ValueError:
                continue
            events = fs.play_events(items)
            if not events or not np.isfinite(f.minutes):
                continue
            # First-round finishes may have no round-model rows on their date.
            fold = folds.setdefault(day, len(folds) % 5)
            model = oof[fold] if day < CUTOFF else w
            stop, done = round(f.minutes * 60), []
            for k in range(f.round):
                if k:
                    try:
                        done.append(
                            index[f.event, f.bout, f.fighter_a, k] - index[f.event, f.bout, f.fighter_b, k]
                        )
                    except KeyError:
                        break
                x, context = fs.inputs(a, b, done, total)
                r, pre = wide.get((day, f.fighter_a, f.fighter_b, k), (None, None))
                p = (
                    detail.winner(model, x, context, r, total, pre)[0]["a"]
                    if done
                    else float(_sigmoid(np.dot(model["win"], x)))
                )
                for t in range(k * ROUND, min((k + 1) * ROUND, stop), STEP):
                    rows.append(
                        (
                            fold,
                            day,
                            f.event + f.bout,
                            k + 1,
                            t,
                            np.log(p / (1 - p)),
                            fs.in_round_inputs(events, t),
                            f.result,
                            p,
                        )
                    )
    return rows


def fit(z, u, y, lam, mu, sd, full=True):
    """Ridge logistic on z*[1, standardised u]; penalty skips the first (scale) term. Newton steps."""
    d = np.column_stack((np.ones(len(z)), (u - mu) / sd)) if full else np.ones((len(z), 1))
    d = d * z[:, None]
    pen = lam * np.eye(d.shape[1])
    pen[0, 0] = 1e-6
    beta = np.zeros(d.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-(z + d @ beta)))
        step = np.linalg.solve(d.T @ (d * (p * (1 - p))[:, None]) + pen, d.T @ (p - y) + pen @ beta)
        beta -= step
        if np.abs(step).max() < 1e-9:
            break
    return beta


def predict(beta, z, u, mu, sd):
    v = np.column_stack((np.ones(len(z)), (u - mu) / sd))[:, : len(beta)]
    return 1 / (1 + np.exp(-(z + (v * z[:, None]) @ beta)))


def in_round(w, train):
    rows = samples(w, train)
    fid = {k: i for i, k in enumerate(dict.fromkeys(r[2] for r in rows))}
    g = np.array([fid[r[2]] for r in rows])
    day = np.array([r[1] for r in rows])
    rnd, t = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
    z, u = np.array([r[5] for r in rows]), np.array([r[6] for r in rows])
    y, p0 = np.array([r[7] for r in rows], float), np.array([r[8] for r in rows])
    tr, te = day < CUTOFF, day >= CUTOFF
    mu, sd = u[tr].mean(0), u[tr].std(0) + 1e-9
    fold = np.array([r[0] for r in rows])
    cv = {}
    for lam in LAMBDAS:
        q = np.zeros(len(y))
        for k in range(5):
            use = tr & (fold != k)
            beta = fit(z[use], u[use], y[use], lam, mu, sd)
            q[tr & (fold == k)] = predict(beta, z[tr & (fold == k)], u[tr & (fold == k)], mu, sd)
        cv[lam] = float(np.mean(-(y[tr] * np.log(q[tr]) + (1 - y[tr]) * np.log(1 - q[tr]))))
    lam = min(cv, key=cv.get)
    beta = fit(z[tr], u[tr], y[tr], lam, mu, sd)
    recal = fit(z[tr], u[tr], y[tr], 0, mu, sd, full=False)
    weights = {"cutoff": CUTOFF, "l2": lam, "mu": mu.tolist(), "sd": sd.tolist(), "beta": beta.tolist()}
    pq, pr = predict(beta, z[te], u[te], mu, sd), predict(recal, z[te], u[te], mu, sd)
    yt, p0t, gt, rt = y[te], p0[te], g[te], rnd[te]
    sq = lambda p: (p - yt) ** 2
    ll = lambda p: -(yt * np.log(p) + (1 - yt) * np.log(1 - p))
    rng, ids = np.random.default_rng(0), np.unique(gt)
    by = {i: np.flatnonzero(gt == i) for i in ids}

    def ci(diff):  # fight-level bootstrap of the mean paired difference
        m = [diff[np.concatenate([by[i] for i in rng.choice(ids, len(ids))])].mean() for _ in range(1000)]
        return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

    def row(mask):
        return {
            k: {"n": int(mask.sum()), "brier": float(sq(p)[mask].mean()), "loss": float(ll(p)[mask].mean())}
            for k, p in (("round_model", p0t), ("recalibrated_only", pr), ("in_round", pq))
        }

    # momentum: win change over the last 60 active s, only within one round and one fight
    prev = np.r_[-1, np.arange(len(t[te]) - 1)]
    ok = (gt == gt[prev]) & (t[te] - t[te][prev] == STEP) & (rt == rt[prev])
    report = {
        "rows": {
            "train": int(tr.sum()),
            "test": int(te.sum()),
            "test_fights": len(ids),
            "step_active_s": STEP,
        },
        "cv_log_loss_by_l2": cv,
        "chosen_l2": lam,
        "beta": dict(
            zip(
                ["scale", "progress", *("last60 " + k for k in fs.KINDS), *("fight " + k for k in fs.KINDS)],
                beta.round(3).tolist(),
            )
        ),
        "all": row(np.ones(len(yt), bool)),
        "by_round": {int(r): row(rt == r) for r in np.unique(rt)},
        "paired_brier_in_round_minus_round": float((sq(pq) - sq(p0t)).mean()),
        "paired_brier_ci95": ci(sq(pq) - sq(p0t)),
        "paired_loss_in_round_minus_round": float((ll(pq) - ll(p0t)).mean()),
        "paired_loss_ci95": ci(ll(pq) - ll(p0t)),
        "calibration_in_round": metrics(yt, pq)["reliability"],
        "calibration_round_model": metrics(yt, p0t)["reliability"],
        "momentum_mean_abs_pp": {
            "in_round": float(100 * np.abs(pq - pq[prev])[ok].mean()),
            "round_model": float(100 * np.abs(p0t - p0t[prev])[ok].mean()),
        },
        "note": "stats in-round: play events carry no fighter, so they only rescale the round model's confidence; not video",
    }
    return report, weights


def save_run(out, report, weights):
    target = ROOT / "inround_weights.json"
    if out.resolve() == target.resolve():
        raise ValueError("report and weights need distinct paths")
    with TemporaryDirectory(dir=target.parent) as a, TemporaryDirectory(dir=out.parent) as b:
        staged_weights, staged_report = Path(a) / target.name, Path(b) / out.name
        staged_weights.write_text(json.dumps(weights, allow_nan=False) + "\n")
        staged_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staged_report.replace(out)
        staged_weights.replace(target)


def replay(w, rows):
    # one state after each completed round, as the live stage would see it
    first = rows.iloc[0]
    a, b = (first.c[1:7] + first.x[:6]) / 2, (first.c[1:7] - first.x[:6]) / 2
    model = fs.StateModel(w)
    model.start(a, b, first.total, first.pre)
    for r in rows.itertuples():
        stats = None if r.r is None else r.r[-1][:, detail.USED]
        model.complete_round(np.asarray(r.x[6:13]), stats)
        frame = Frame(0.0, np.zeros((1, 1, 3)), r.n + 1, 0.0)
        pc = Perception(0.0, "unknown", 0.0, None, ({}, {}))
        yield model.update(frame, pc, Danger(0, 60, None, None, None)), dict(model.method)


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/fight_state_report.json")
    out = ap.parse_args().out  # parse before the long run so a bad flag fails at once
    if not Path(out).parent.is_dir():
        raise SystemExit(f"{Path(out).parent} does not exist: create the folder or pick another --out")
    with cli_errors():
        report, weights = run()
        save_run(Path(out), report, weights)
        for k in ("state", "round_model", "elo_only"):
            m = report[k]
            print(f"{k:12} n={m['n']} acc={m['accuracy']:.4f} brier={m['brier']:.4f} loss={m['loss']:.4f}")
        print({k: report[k] for k in report if k not in ("state", "round_model", "elo_only")})
