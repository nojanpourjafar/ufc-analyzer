"""Score probabilistic predictions: accuracy, Brier score, log loss, calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd

RESAMPLES = 5_000
BOOTSTRAP_SEED = 42


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error of probabilities. Lower is better; a coin flip scores 0.25."""
    return float(np.mean((p - y) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Lower is better; a coin flip scores ~0.693."""
    return float(np.mean(_losses(p, y, eps)))


def _losses(p: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p >= 0.5) == (y == 1)))


def paired_bootstrap(fights: pd.DataFrame, benchmark: str) -> dict:
    """Model minus benchmark on the same decisive fights, with event percentile intervals."""
    if fights.empty or fights["event"].isna().any():
        raise ValueError("paired bootstrap requires fights with event names")
    model, base, y = (fights[c].to_numpy(float) for c in ("p_model", benchmark, "result"))
    if not np.isin(y, [0, 1]).all() or not all(((0 <= p) & (p <= 1)).all() for p in (model, base)):
        raise ValueError("expected decisive results and paired probabilities in [0, 1]")

    event, names = pd.factorize(fights["event"], sort=True)
    n = len(names)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(RESAMPLES, n))
    # A sampled card contributes every fight, including when drawn multiple times.
    counts = np.bincount(event)[draws].sum(axis=1)
    correct = (model >= 0.5) == (y == 1)
    baseline_correct = (base >= 0.5) == (y == 1)
    result = {}
    for metric, diff in (
        ("log_loss", _losses(model, y) - _losses(base, y)),
        ("accuracy", correct.astype(int) - baseline_correct),
    ):
        totals = np.bincount(event, weights=diff)
        samples = totals[draws].sum(axis=1) / counts
        result[metric] = {"delta": float(diff.mean()), "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}
    return result


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Group predictions into probability buckets and compare to how often fighter_a won.

    A well-calibrated model has predicted ~= actual in every bucket.
    """
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    df = pd.DataFrame({"bucket": idx, "p": p, "y": y})
    table = df.groupby("bucket").agg(fights=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    table.index = [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in table.index]
    return table.round(3)


def summarize(p: np.ndarray, y: np.ndarray) -> dict[str, dict[str, float]]:
    """Score the model next to a coin-flip baseline (always 50%).

    Fighter order is alphabetical, so 50% is the honest no-information baseline.
    """
    base = np.full(len(y), 0.5)
    return {
        name: {"accuracy": accuracy(q, y), "brier": brier(q, y), "log_loss": log_loss(q, y)}
        for name, q in (("elo", p), ("coin_flip", base))
    }


MIN_EVENTS = 5


def score_live(picks: pd.DataFrame, benchmarks: dict[str, str]) -> dict:
    """Score logged picks (columns p_model, result, event, date, plus the benchmark columns) on one cohort.

    Each benchmark is scored only on the rows where it exists, and the model is re-scored on those same rows,
    so every difference is paired. Returns accuracy, log loss, Brier, N and event-bootstrap intervals.
    """
    out = {"n": len(picks), "events": int(picks["event"].nunique())}
    if picks.empty:
        return out
    out["start"], out["end"] = str(picks["date"].min())[:10], str(picks["date"].max())[:10]
    out["model"] = summarize_one(picks["p_model"].to_numpy(float), picks["result"].to_numpy(float))
    for name, col in benchmarks.items():
        rows = picks[picks[col].notna()]
        block = {"n": len(rows), "events": int(rows["event"].nunique())}
        if len(rows):
            y = rows["result"].to_numpy(float)
            block["model"] = summarize_one(rows["p_model"].to_numpy(float), y)
            block["benchmark"] = summarize_one(rows[col].to_numpy(float), y)
            # resampling fewer than MIN_EVENTS events gives a falsely narrow interval, so give none
            if block["events"] >= MIN_EVENTS:
                block["paired_vs_model"] = paired_bootstrap(rows, col)  # model minus benchmark
        out[name] = block
    return out


def summarize_one(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {"accuracy": accuracy(p, y), "brier": brier(p, y), "log_loss": log_loss(p, y)}
