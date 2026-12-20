"""Walk-forward backtests. Every prediction uses only fights dated before it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ufc_analyzer.elo import run_elo
from ufc_analyzer.evaluate import log_loss
from ufc_analyzer.features import FEATURES, build_features, keyed_fights
from ufc_analyzer.market import attach_odds, paper_bets
from ufc_analyzer.model import walk_forward_model

K_GRID = (16.0, 24.0, 32.0, 48.0, 64.0, 96.0)
FIRST_YEAR = 2010


def walk_forward(fights: pd.DataFrame, ks=K_GRID, first_year: int = FIRST_YEAR) -> pd.DataFrame:
    """Elo only. Return the decisive fights from first_year on, with p_a (pre-fight P(fighter_a wins)) and k.

    For each test year Y, K is the value with the lowest log loss on decisive fights dated before Y.
    Elo only looks backwards, so one full run per K gives the same pre-fight probabilities as a run
    stopped at the end of Y-1; choosing K never sees year Y or anything later. Draws update ratings
    but are left out of scoring.
    """
    keyed = keyed_fights(fights)
    probs = {k: run_elo(keyed, k)[0] for k in ks}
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


def best_k(fights: pd.DataFrame, before_year: int, ks=K_GRID) -> float:
    """The Elo K with the lowest log loss on decisive fights dated before before_year."""
    history = keyed_fights(fights[fights["date"].dt.year < before_year])
    y = history["result"].to_numpy(dtype=float)
    decisive = y != 0.5
    if not decisive.any():
        raise ValueError(f"no decisive fights before {before_year} to choose K from")
    return min(ks, key=lambda k: log_loss(run_elo(history, k)[0][decisive], y[decisive]))


def live_k(fights: pd.DataFrame, first_year: int = FIRST_YEAR) -> float:
    """Freeze the model's feature K before the first walk-forward year, including for live fits."""
    return best_k(fights, first_year)


@dataclass
class Backtest:
    scored: pd.DataFrame  # decisive fights from first_year on: p_elo, k_elo, p_model
    matched: pd.DataFrame  # the scored fights that have betting odds, plus dec_a, dec_b, p_market
    bets: pd.DataFrame  # paper bets placed where the model disagreed with the market by min_edge
    k_features: float  # the Elo K inside the model's features, chosen on pre-first_year fights


def run_backtest(
    tables: dict[str, pd.DataFrame], first_year: int = FIRST_YEAR, min_edge: float = 0.05
) -> Backtest:
    fights = tables["fights"]
    k = live_k(fights, first_year)
    X, _ = build_features(fights, tables["fight_stats"], tables["fighters"], k)
    p_model = walk_forward_model(fights, X[FEATURES], first_year)
    elo = walk_forward(fights, first_year=first_year)

    keep = (fights["date"].dt.year >= first_year) & (fights["result"] != 0.5)
    scored = fights.assign(p_model=p_model)[keep].reset_index(drop=True)
    # walk_forward keeps the same rows in the same order
    scored = scored.assign(p_elo=elo["p_a"].to_numpy(), k_elo=elo["k"].to_numpy())
    matched = attach_odds(scored, tables["odds"])
    return Backtest(scored, matched, paper_bets(matched, "p_model", min_edge), k)
