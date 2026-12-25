"""Fight model: L2-regularised logistic regression on the pre-fight feature differences.

Every feature is "fighter_a minus fighter_b", and the model has no intercept, so it is symmetric by
construction: swapping the two fighters flips every feature's sign and gives exactly 1 - p.
Unknown differences (e.g. a missing reach) count as 0, meaning "no known difference".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ufc_analyzer.features import FEATURES, FighterHistory

PREFIGHT_L2 = 50.0  # the ridge of the pre-fight model


@dataclass
class LogisticModel:
    scale: np.ndarray  # root-mean-square of each feature in training, so weights are per standard unit
    coef: np.ndarray


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit(X: np.ndarray, y: np.ndarray, l2: float = 5.0, max_iter: int = 50) -> LogisticModel:
    """Fit on decisive fights (y is 0 or 1) by Newton's method; the loss is convex, so this converges."""
    if not len(y) or not np.isin(y, (0, 1)).all():
        raise ValueError("training requires decisive results (0 or 1)")
    X = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0)
    scale = np.sqrt((X**2).mean(axis=0))
    scale[scale == 0] = 1.0
    Z = X / scale
    w = np.zeros(Z.shape[1])
    ridge = l2 * np.eye(Z.shape[1])
    for _ in range(max_iter):
        p = _sigmoid(Z @ w)
        grad = Z.T @ (p - y) + ridge @ w
        hess = (Z * (p * (1 - p))[:, None]).T @ Z + ridge
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return LogisticModel(scale, w)


def predict(model: LogisticModel, X: np.ndarray) -> np.ndarray:
    """P(fighter_a wins) for each row."""
    X = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0)
    # Summed row by row, so one fight alone gets the same bits as it does inside a batch.
    return _sigmoid(np.ascontiguousarray((X / model.scale) * model.coef).sum(axis=1))


def fit_prefight(X: pd.DataFrame, result: np.ndarray, rows: np.ndarray | None = None) -> LogisticModel:
    """The pre-fight model, fitted on the decisive fights among `rows` (all of them by default)."""
    result = np.asarray(result, dtype=float)
    use = result != 0.5 if rows is None else rows & (result != 0.5)
    return fit(X[FEATURES].to_numpy(dtype=float)[use], result[use], PREFIGHT_L2)


def matchup(model: LogisticModel, hist: FighterHistory, a: str, b: str, date: pd.Timestamp):
    """(P(first wins), first's feature row, swapped) for one bout; `swapped` means first is b.

    The fighters are taken in name order, as the training rows are, so swapping a and b mirrors exactly.
    """
    swapped = (hist.names.get(a, a), a) > (hist.names.get(b, b), b)
    row = hist.features(*((b, a) if swapped else (a, b)), date)
    x = np.array([[row[f] for f in FEATURES]], dtype=float)
    return float(predict(model, x)[0]), x, swapped


def walk_forward_model(
    fights: pd.DataFrame,
    X: pd.DataFrame,
    first_year: int = 2010,
    features: list[str] = FEATURES,
    l2: float = PREFIGHT_L2,
) -> np.ndarray:
    """P(fighter_a wins) for every fight from first_year on (NaN before), refitting once per year.

    Each year's model is trained only on decisive fights dated before that year.
    """
    year = fights["date"].dt.year.to_numpy()
    y = fights["result"].to_numpy(dtype=float)
    Xv = X[features].to_numpy(dtype=float)
    p = np.full(len(fights), np.nan)
    for test_year in range(first_year, int(year.max()) + 1):
        train = (year < test_year) & (y != 0.5)
        now = year == test_year
        if now.any():
            p[now] = predict(fit(Xv[train], y[train], l2), Xv[now])
    return p


def coefficients(model: LogisticModel) -> pd.Series:
    """Weight of each feature: how much one standard unit of advantage moves the log-odds."""
    return pd.Series(model.coef, index=FEATURES).sort_values(key=abs, ascending=False)
