from datetime import date

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer import inplay_bench as bench
from ufc_analyzer import inplay_markets as mk
from ufc_analyzer import inplay_risk as risk


def market(ticker, label, other, event="KXUFCFIGHT-26JAN03AABBB", day="Jan 3, 2026"):
    return {
        "ticker": ticker,
        "event_ticker": event,
        "yes_sub_title": label,
        "rules_primary": f"If {label} wins the {label} vs {other} professional MMA fight originally "
        f"scheduled for {day}, then the market resolves to Yes.",
    }


def pair():
    return [
        market("KXUFCFIGHT-26JAN03AABBB-AA", "Al Aa", "Bo Bb"),
        market("KXUFCFIGHT-26JAN03AABBB-BB", "Bo Bb", "Al Aa"),
    ]


def test_contract_day():
    assert mk.contract_day("KXUFCFIGHT-26JAN03AABBB") == date(2026, 1, 3)
    assert mk.contract_day("no-date-here") is None


def test_winner_pair_accepts_exact_wording_only():
    assert mk.winner_pair(pair(), "Al Aa", "Bo Bb", "2026-01-03") == {
        "KXUFCFIGHT-26JAN03AABBB-AA": "a",
        "KXUFCFIGHT-26JAN03AABBB-BB": "b",
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m[:1],  # one side only
        lambda m: [m[0], m[0]],  # duplicate side
        lambda m: [m[0] | {"rules_primary": "If Al Aa loses ..."}, m[1]],
        lambda m: [m[0] | {"ticker": "OTHER-AA"}, m[1]],
        lambda m: [m[0], m[1] | {"event_ticker": "KXUFCFIGHT-26JAN03ZZZZZ"}],
        lambda m: [m[0] | {"yes_sub_title": ""}, m[1]],
        lambda m: [x | {"event_ticker": "KXUFCMOV-26JAN03AABBB"} for x in m],  # wrong series
    ],
)
def test_winner_pair_rejects_unverified_markets(mutate):
    assert mk.winner_pair(mutate(pair()), "Al Aa", "Bo Bb", "2026-01-03") == {}


def test_winner_pair_rejects_wrong_day_and_same_names():
    assert mk.winner_pair(pair(), "Al Aa", "Bo Bb", "2026-01-04") == {}
    assert mk.winner_pair(pair(), "Al Aa", "al  aa", "2026-01-03") == {}


def test_probability_branches():
    row = {
        "prob": {
            "a_sub": 0.1,
            "a_ko": 0.2,
            "a_decision": 0.2,
            "b_sub": 0.1,
            "b_ko": 0.1,
            "b_decision": 0.3,
            "a": 0.5,
        },
        "finish_mass": {"1": 0.2},
    }
    assert mk.probability(row, "a") == 0.5
    assert mk.probability(row, "distance") == pytest.approx(0.5)
    assert mk.probability(row, "sub") == pytest.approx(0.2)
    assert mk.probability(row, "round_1") == 0.2
    assert mk.probability(row, "round_2") is None  # unmodelled round: no price invented
    assert mk.probability(row, "a_round_1") == pytest.approx(0.2 * 0.3 / 0.5)


def test_fight_clock_rejects_missing_or_backwards_clock():
    def play(t, text, n=1):
        return {"wallclock": t * 60.0, "text": text, "period": {"number": n}}

    starts, end = mk.fight_clock([play(1, "Round Start"), play(9, "Fight Over")], "k")
    assert starts[1] < end
    for items in (
        [],
        [play(1, "Round Start")],
        [play(9, "Fight Over")],
        [play(5, "Round Start"), play(2, "Fight Over")],
    ):
        with pytest.raises(ValueError, match="missing fight clock"):
            mk.fight_clock(items, "k")


def test_prefixes_rejects_gaps_and_duplicates():
    def frame(ns):
        return pd.DataFrame(
            {"date": "d", "event": "e", "a": "a", "b": "b", "n": ns, "x": [np.ones(2)] * len(ns)}
        )

    out = bench.prefixes(frame([1, 2]), np.ones(2))
    assert out.shape == (2, 4, 2) and out[0, 1].sum() == 0  # padding strictly after the score index
    for bad in ([2], [1, 1], [1, 3], [1, 2, 3, 4, 5]):
        with pytest.raises(ValueError, match="missing or duplicate"):
            bench.prefixes(frame(bad), np.ones(2))


def test_bayes_empty_training_falls_back_to_prior_and_ties_to_half():
    p = bench.bayes(np.zeros((0, 4)), np.zeros(0), np.array([[100.0, 0, 0, 0], [0.0, 0, 0, 0]]))
    assert p[0] > 0.5 and p[1] == 0.5
    sym = bench.bayes(np.array([[100.0, 0, 1, 0]]), np.array([1.0]), np.array([[-100.0, 0, -1, 0]]))
    assert 0 < sym[0] < 0.5  # mirrored fighter order gives the mirrored forecast


def events(*rows):
    return [{"wallclock": float(t), "text": text, "period": {"number": n}} for t, text, n in rows]


def test_ticks_stop_at_fight_over_and_ignore_other_rounds():
    items = events((0, "Round Start", 1), (20, "Takedown", 1), (21, "Knockdown", 2), (40, "Fight Over", 1))
    out = list(risk.ticks(items))
    assert [round(t) for _, t, _ in out] == [0, 15, 30]
    counts = out[-1][2]
    assert counts[risk.ACTIONS.index("takedown")] == 1 and counts[risk.ACTIONS.index("knockdown")] == 0
    assert list(risk.ticks([])) == []


def test_ticks_skip_out_of_order_round_start():
    assert list(risk.ticks(events((0, "Round Start", 2), (60, "Fight Over", 2)))) == []


def test_design_validates_inputs():
    a = b = np.zeros(6)
    assert risk.design(a, b, 3, [0, 15]).shape[0] == 2
    for kwargs, error in (
        ({"a": np.zeros(5), "b": b, "total": 3, "seconds": [0]}, "invalid fighter priors"),
        ({"a": np.array([np.nan] * 6), "b": b, "total": 3, "seconds": [0]}, "invalid fighter priors"),
        ({"a": a, "b": b, "total": 4, "seconds": [0]}, "invalid fight clock"),
        ({"a": a, "b": b, "total": 3, "seconds": [900]}, "invalid fight clock"),
        ({"a": a, "b": b, "total": 3, "seconds": [-1]}, "invalid fight clock"),
        ({"a": a, "b": b, "total": 3, "seconds": [0], "events": np.zeros((1, 3))}, "invalid event vectors"),
        (
            {
                "a": a,
                "b": b,
                "total": 3,
                "seconds": [0],
                "events": np.full((1, 2 * len(risk.ACTIONS)), np.nan),
            },
            "nonfinite feature",
        ),
    ):
        with pytest.raises(ValueError, match=error):
            risk.design(**kwargs)
