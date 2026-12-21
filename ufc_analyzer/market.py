"""Compare model probabilities with betting odds, and paper-trade the disagreements.

No real money: `paper_bets` only replays what flat 1-unit bets would have returned.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd


def american_to_decimal(odds: np.ndarray) -> np.ndarray:
    """-150 -> 1.667, +130 -> 2.30 (total return per unit staked)."""
    odds = np.asarray(odds, dtype=float)
    return np.where(odds > 0, 1 + odds / 100, 1 + 100 / -odds)


def no_vig_prob(dec_a: np.ndarray, dec_b: np.ndarray) -> np.ndarray:
    """Market probability for side a, with the bookmaker's margin removed proportionally."""
    ia, ib = 1 / np.asarray(dec_a), 1 / np.asarray(dec_b)
    return ia / (ia + ib)


def name_key(name: str) -> str:
    """'José Aldo' and 'Jose  Aldo' -> 'josealdo'."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", plain.lower())


def attach_odds(scored: pd.DataFrame, odds: pd.DataFrame, max_days: int = 1) -> pd.DataFrame:
    """Return the fights in `scored` that have odds, with dec_a, dec_b (decimal odds) and p_market.

    Match both fighters' names and the closest date within max_days. Drop conflicting closest quotes.
    """
    o = odds.assign(
        key=[frozenset((name_key(r), name_key(b))) for r, b in zip(odds["red"], odds["blue"])],
        red_key=odds["red"].map(name_key),
        odds_date=odds["date"],
    )[["key", "red_key", "odds_date", "red_odds", "blue_odds"]]
    s = scored.assign(
        key=[frozenset((name_key(a), name_key(b))) for a, b in zip(scored["fighter_a"], scored["fighter_b"])]
    )
    m = s.merge(o, on="key", how="inner")
    fight = ["date", "fighter_a", "fighter_b"]
    distance = (m["date"] - m["odds_date"]).abs()
    closest = distance.groupby([m[col] for col in fight]).transform("min")
    m = m[(distance == closest) & (closest <= pd.Timedelta(days=max_days))]
    a_is_red = m["fighter_a"].map(name_key) == m["red_key"]
    dec_red, dec_blue = american_to_decimal(m["red_odds"]), american_to_decimal(m["blue_odds"])
    m = m.assign(dec_a=np.where(a_is_red, dec_red, dec_blue), dec_b=np.where(a_is_red, dec_blue, dec_red))
    m = m.drop_duplicates(subset=[*fight, "dec_a", "dec_b"]).drop_duplicates(subset=fight, keep=False)
    m["p_market"] = no_vig_prob(m["dec_a"], m["dec_b"])
    return m.drop(columns=["key", "red_key", "odds_date", "red_odds", "blue_odds"]).reset_index(drop=True)


def paper_bets(df: pd.DataFrame, p_col: str, min_edge: float = 0.05) -> pd.DataFrame:
    """Bet 1 unit on a side whenever the model's probability beats the no-vig market by min_edge.

    Returns one row per bet with the side, edge, decimal odds and profit (odds - 1 on a win, -1 on a loss).
    """
    edge_a = df[p_col] - df["p_market"]
    pick_a = edge_a >= min_edge
    pick_b = -edge_a >= min_edge
    bets = df[pick_a | pick_b].copy()
    on_a = pick_a[pick_a | pick_b].to_numpy()
    bets["side"] = np.where(on_a, bets["fighter_a"], bets["fighter_b"])
    bets["edge"] = np.where(on_a, edge_a[pick_a | pick_b], -edge_a[pick_a | pick_b])
    bets["odds"] = np.where(on_a, bets["dec_a"], bets["dec_b"])
    won = np.where(on_a, bets["result"] == 1, bets["result"] == 0)
    bets["profit"] = np.where(won, bets["odds"] - 1, -1.0)
    return bets
