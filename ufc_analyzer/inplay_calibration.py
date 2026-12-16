"""Model comparison on a separate, forward validation card sequence."""

import numpy as np

from .inplay import beta, metrics
from .model import _sigmoid


def pav(p, y):
    values, index = np.unique(p, return_inverse=True)
    totals = np.bincount(index.flatten(), weights=y)
    counts = np.bincount(index.flatten())
    stack = []
    for end, positive, size in zip(values, totals, counts):
        while stack and stack[-1][1] * size >= positive * stack[-1][2]:
            _, wins, n = stack.pop()
            positive += wins
            size += n
        stack.append((end, positive, size))
    return np.array([(v, w / n) for v, w, n in stack]).T


def compare(frame):
    def sample(mask):
        rows = frame[mask]
        return np.stack(rows.x), rows.y.to_numpy()

    x, y = sample(frame.date < "2024")
    v, t = sample(frame.date.str.startswith("2024"))
    test, truth = sample(frame.date.str.startswith("2025"))
    base = beta(x, y, 5)
    z = v @ base
    augmented = np.r_[z, -z]
    labels = np.r_[t, 1 - t]
    slope = beta(augmented[:, None], labels, 1)[0]
    bounds, rates = pav(_sigmoid(augmented), labels)

    def isotonic(logits):
        return rates[np.searchsorted(bounds, _sigmoid(logits)).clip(max=len(rates) - 1)]

    raw = test @ base
    p = _sigmoid(raw)
    forecasts = {
        "elo": _sigmoid(test[:, 0] * np.log(10) / 400),
        "ridge": p,
        "platt": _sigmoid(slope * raw),
        "isotonic": (isotonic(raw) + 1 - isotonic(-raw)) / 2,
        "ensemble": (p + _sigmoid(test @ beta(x, y, 200))) / 2,
    }
    return {name: metrics(truth, values) for name, values in forecasts.items()}
