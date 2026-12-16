"""Pure forecasting functions. The score API never accepts a fight result or duration."""

from pathlib import Path

import numpy as np

from .evaluate import accuracy, brier, log_loss
from .model import _sigmoid, fit

ROOT = Path("data")
WEIGHTS = Path(__file__).with_name("inplay_weights.json")
METHODS = ("sub", "ko", "decision")
ROUND_FIELDS = ("kd", "sig_landed", "sig_attempted", "td_landed", "td_attempted", "sub_att", "ctrl_sec")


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


def score(w, x, c):
    win = float(_sigmoid(np.dot(w["win"], x)))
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
