"""Pure forecasting functions. The score API never accepts a fight result or duration."""

import json
from pathlib import Path

import numpy as np

from .evaluate import accuracy, brier, log_loss
from .model import _sigmoid, fit

ROOT = Path("data")
WEIGHTS = Path(__file__).with_name("inplay_weights.json")
METHODS = ("sub", "ko", "decision")
ROUND_FIELDS = ("kd", "sig_landed", "sig_attempted", "td_landed", "td_attempted", "sub_att", "ctrl_sec")

# Weights are positional, so the file carries these names and is refused if they differ.
VERSION = 2
PRIOR_NAMES = ("elo", "win_rate", "submission_win", "submission_loss", "ko_win", "ko_loss")
WIN_NAMES = (
    *PRIOR_NAMES,
    *(f"{when}_{name}" for when in ("last", "total") for name in ROUND_FIELDS),
    "margin",
    "margin_per_round_left",
)
COMBINED_NAMES = (
    *WIN_NAMES,
    "prefight_logit",
    *("share_" + k for k in ("sig", "head", "ctrl", "ground")),
    *("trend_" + k for k in ("sig", "head", "td", "ctrl")),
    "scorecard_lead",
    "scorecard_win",
)
JUDGE_NAMES = ("kd", "head_l", "body_l", "leg_l", "ground_l", "td_l", "sub", "rev", "ctrl")


def load_weights(path=None):
    """The saved round model, or ValueError if it was written for other inputs."""
    path = path or WEIGHTS
    w = json.loads(path.read_text())
    try:
        both = w["combined"]
        context = 16  # len(c) from features()
        method = len(WIN_NAMES) + context
        heads = [
            (w["win"], len(WIN_NAMES)),
            (w["sub"], method),
            (w["ko"], method),
            (w["timing"], context + 4),  # inplay_training.hazard_features
            (both["win"], len(COMBINED_NAMES)),
            (both["judge"], len(JUDGE_NAMES)),
        ]
        ok = (
            w["version"] == VERSION
            and w["features"] == list(WIN_NAMES)
            and both["features"] == list(COMBINED_NAMES)
            and both["judge_features"] == list(JUDGE_NAMES)
            and all(np.shape(v) == (size,) and np.isfinite(v).all() for v, size in heads)
        )
    except (KeyError, TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"{path} does not match this code: run python scripts/ufc_inplay.py train")
    return w


def features(a, b, rounds, total):
    """Priors and signed A-minus-B round rows, ending at a confirmed break."""
    a, b, d = (np.asarray(v, dtype=float) for v in (a, b, rounds))
    n = len(d)
    if total not in (3, 5) or not 0 < n < total or d.shape != (n, 7) or a.shape != (6,) or b.shape != (6,):
        raise ValueError("invalid scheduled fight, prior or round dimensions")
    if not all(np.isfinite(v).all() for v in (a, b, d)):
        raise ValueError("nonfinite input")
    margin = np.tanh(d @ np.array([2, 0.09, 0, 0.4, 0, 0.4, 0.006])).sum()
    # Even context cannot bias the choice of winner when corners are swapped.
    x = np.concatenate((a - b, d[-1], d.sum(0), [margin, margin / (total - n)]))
    c = np.concatenate(([1], a + b, [n, total - n], np.abs(d.sum(0))))
    return x, c


def beta(x, y, l2):
    model = fit(np.asarray(x, float), np.asarray(y, float), l2=l2)
    return (model.coef / model.scale).tolist()


def train(frame, l2=5):
    x = np.stack(frame.x)
    y = frame.y.to_numpy()
    kind = frame.m.to_numpy()
    oriented = np.column_stack((x * (2 * y[:, None] - 1), np.stack(frame.c)))
    other = kind != 0
    return {
        "win": beta(x, y, l2),
        "sub": beta(oriented, kind == 0, l2),
        "ko": beta(oriented[other], kind[other] == 1, l2),
    }


def score(w, x, c, combined=None):
    """`combined` holds the winner head's wider inputs; the method heads always read x and c."""
    coef, v = (w["win"], x) if combined is None else (w["combined"]["win"], combined)
    win = float(_sigmoid(np.dot(coef, v)))
    result = {"a": win, "b": 1 - win}
    for side, sign in [("a", 1), ("b", -1)]:
        v = np.concatenate((sign * x, c))
        sub, ko = [float(_sigmoid(np.dot(w[key], v))) for key in ("sub", "ko")]
        for method, risk in zip(METHODS, (sub, (1 - sub) * ko, (1 - sub) * (1 - ko))):
            result[f"{side}_{method}"] = result[side] * risk
    return result


def metrics(y, p):
    p, y = np.asarray(p, float), np.asarray(y, float)
    if not len(p) or p.shape != y.shape or not ((p >= 0) & (p <= 1)).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("invalid probability sample")
    bins = np.minimum((p * 10).astype(int), 9)
    points = []
    for i in np.unique(bins):
        use = bins == i
        points.append([int(use.sum()), float(p[use].mean()), float(y[use].mean())])
    return {
        "n": len(y),
        "accuracy": accuracy(p, y),
        "brier": brier(p, y),
        "loss": log_loss(p, y),
        "reliability": points,
    }
