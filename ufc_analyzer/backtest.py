"""Walk-forward backtest: each year is predicted with a K chosen only from earlier fights."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ufc_analyzer.elo import run_elo
from ufc_analyzer.evaluate import log_loss

K_GRID = (16.0, 24.0, 32.0, 48.0, 64.0, 96.0)


def walk_forward(fights: pd.DataFrame, ks=K_GRID, first_year: int = 2010) -> pd.DataFrame:
    """Return the decisive fights from first_year on, with columns p_a (pre-fight P(fighter_a wins)) and k.

    For each test year Y, K is the value with the lowest log loss on decisive fights dated before Y.
    Elo only looks backwards, so one full run per K gives the same pre-fight probabilities as a run
    stopped at the end of Y-1; choosing K never sees year Y or anything later. Draws update ratings
    but are left out of scoring.
    """
    probs = {k: run_elo(fights, k)[0] for k in ks}
    year = fights["date"].dt.year.to_numpy()
    y = fights["result"].to_numpy(dtype=float)
    decisive = y != 0.5
    p_out = np.full(len(fights), np.nan)
    k_out = np.full(len(fights), np.nan)
    for test_year in sorted(set(year[year >= first_year])):
        past = (year < test_year) & decisive
        if not past.any():
            raise ValueError(f"no fights before {test_year} to choose K from")
        best = min(ks, key=lambda k: log_loss(probs[k][past], y[past]))
        now = year == test_year
        p_out[now] = probs[best][now]
        k_out[now] = best
    keep = (year >= first_year) & decisive
    return fights.assign(p_a=p_out, k=k_out)[keep].reset_index(drop=True)
