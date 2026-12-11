"""Offline tests: data cleaning, Elo behaviour, no look-ahead, and metrics."""

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer.backtest import walk_forward
from ufc_analyzer.data import to_fights
from ufc_analyzer.elo import EloModel, run_elo
from ufc_analyzer.evaluate import brier, log_loss, summarize


def _raw():
    results = pd.DataFrame(
        {
            "EVENT": ["UFC 2 ", "UFC 2", "UFC 1", "UFC 1", "Lost Event"],
            "BOUT": ["Zed Z vs. Amy A ", "Bob B vs. Cal C", "Amy A vs. Bob B", "Cal C vs. Dan D", "X vs. Y"],
            "OUTCOME": ["W/L", "D/D", "L/W", "NC/NC", "W/L"],
            "WEIGHTCLASS": ["Open"] * 5,
            "METHOD": ["KO/TKO"] * 5,
            "ROUND": [2, 3, 1, 1, 1],
            "TIME": ["1:30", "5:00", "4:00", "0:10", "1:00"],
            "TIME FORMAT": ["3 Rnd (5-5-5)"] * 5,
        }
    )
    events = pd.DataFrame({"EVENT": ["UFC 1", "UFC 2 "], "DATE": ["March 11, 1994", "  June 01, 1994"]})
    return results, events


def test_to_fights_orders_fighters_flips_results_and_drops_junk():
    fights, unmatched = to_fights(*_raw())
    assert unmatched == 1  # "Lost Event" has no date
    assert len(fights) == 3  # the no-contest is gone
    assert fights["date"].is_monotonic_increasing
    rows = fights[["fighter_a", "fighter_b", "result"]].values.tolist()
    assert rows[0] == ["Amy A", "Bob B", 0.0]  # Bob won
    # source listed Zed first and he won; alphabetical order puts Amy first, so the result flips to 0
    assert ["Amy A", "Zed Z", 0.0] in rows
    assert ["Bob B", "Cal C", 0.5] in rows


def test_to_fights_rejects_unknown_outcome():
    results, events = _raw()
    results.loc[0, "OUTCOME"] = "W/W"
    with pytest.raises(ValueError, match="OUTCOME"):
        to_fights(results, events)


def test_elo_update_is_zero_sum_and_rewards_winner():
    m = EloModel()
    assert m.win_prob("A", "B") == 0.5
    m.update("A", "B", 1.0)
    assert m.rating("A") > m.mean > m.rating("B")
    assert abs(m.rating("A") + m.rating("B") - 2 * m.mean) < 1e-9


def test_same_card_fights_use_pre_card_ratings():
    day = pd.Timestamp("2020-01-01")
    fights = pd.DataFrame(
        {"date": [day, day], "fighter_a": ["A", "A"], "fighter_b": ["B", "C"], "result": [1.0, 1.0]}
    )
    probs, _ = run_elo(fights)
    assert probs.tolist() == [0.5, 0.5]  # A's first win that night doesn't inform the second fight


def _simulate(fighters=120, years=8, per_year=600, seed=0):
    """Fighters with fixed true skill fight random opponents; the stronger one wins more often."""
    rng = np.random.default_rng(seed)
    names = [f"F{i:03d}" for i in range(fighters)]
    skill = dict(zip(names, rng.normal(0, 1, fighters)))
    rows = []
    for yr in range(years):
        for n in range(per_year):
            a, b = sorted(rng.choice(names, 2, replace=False))
            win = rng.random() < 1 / (1 + np.exp(-(skill[a] - skill[b])))
            rows.append((pd.Timestamp(2010 + yr, 1, 1) + pd.Timedelta(days=n // 10), a, b, float(win)))
    return pd.DataFrame(rows, columns=["date", "fighter_a", "fighter_b", "result"])


def test_walk_forward_never_uses_future_fights():
    fights = _simulate()
    before = walk_forward(fights, first_year=2012)
    # scramble every result from 2015 on; predictions for 2012-2014 must not change
    changed = fights.copy()
    future = changed["date"].dt.year >= 2015
    changed.loc[future, "result"] = 1.0 - changed.loc[future, "result"]
    after = walk_forward(changed, first_year=2012)
    early = before["date"].dt.year < 2015
    assert early.sum() > 0
    np.testing.assert_array_equal(before.loc[early, "p_a"], after.loc[early, "p_a"])
    np.testing.assert_array_equal(before.loc[early, "k"], after.loc[early, "k"])


def test_elo_beats_coin_flip_on_simulated_fights():
    scored = walk_forward(_simulate(), first_year=2012)
    s = summarize(scored["p_a"].to_numpy(), scored["result"].to_numpy())
    assert s["elo"]["log_loss"] < s["coin_flip"]["log_loss"]
    assert s["elo"]["brier"] < s["coin_flip"]["brier"]
    assert s["elo"]["accuracy"] > 0.6


def test_metrics_known_values():
    y = np.array([1.0, 0.0])
    half = np.array([0.5, 0.5])
    assert brier(half, y) == 0.25
    assert abs(log_loss(half, y) - np.log(2)) < 1e-12
    assert brier(y, y) == 0.0
