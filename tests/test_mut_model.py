"""Edge-case tests for the pre-fight model, walk-forward, odds maths and live pick grading.

Each test pins a boundary or a sign that a one-character slip in the source would otherwise move
without any other test noticing.
"""

import numpy as np
import pandas as pd
import pytest
from test_features_model_market import _sim

from ufc_analyzer.backtest import walk_forward
from ufc_analyzer.elo import run_elo
from ufc_analyzer.evaluate import calibration_table, paired_bootstrap, score_live
from ufc_analyzer.features import FEATURES, FighterHistory, build_features
from ufc_analyzer.live import LiveModel, grade, make_picks, open_bouts, reasons, train_live
from ufc_analyzer.market import attach_odds, paper_bets
from ufc_analyzer.model import LogisticModel, coefficients, fit, predict

PROFILES = pd.DataFrame(columns=["name", "height_in", "reach_in", "dob"])
DAY = pd.Timestamp("2024-01-01")
STATS = {
    "sig_landed": 20,
    "sig_attempted": 30,
    "td_landed": 2,
    "td_attempted": 4,
    "sub_att": 3,
    "kd": 1,
    "ctrl_sec": 30,
}


def _update(hist, result, method="Decision - Unanimous", minutes=15.0, a=None, b=None, date=DAY):
    hist.update("A", "B", result, date, method, minutes, a, b)


# --- features -------------------------------------------------------------------------------------


def test_win_rate_is_shrunk_toward_half_and_loser_gets_the_mirror_image():
    hist = FighterHistory(PROFILES, k=32)
    _update(hist, 1.0)
    later = DAY + pd.Timedelta(days=9)
    assert hist.side("A", later)["win_rate"] == pytest.approx(2 / 3)
    assert hist.side("B", later)["win_rate"] == pytest.approx(1 / 3)
    assert hist.side("A", later)["days_since_last"] == 9


def test_age_is_in_julian_years():
    fighters = pd.DataFrame(
        {"name": ["A"], "height_in": [70.0], "reach_in": [72.0], "dob": [pd.Timestamp("1990-03-05")]}
    )
    when = pd.Timestamp("2024-03-05")
    assert FighterHistory(fighters, 32).side("A", when)["age"] == pytest.approx(
        (when - pd.Timestamp("1990-03-05")).days / 365.25
    )


def test_a_drawn_finish_credits_nobody():
    hist = FighterHistory(PROFILES, k=32)
    _update(hist, 0.5, method="KO/TKO")
    for name in "AB":
        assert hist.record[name]["finish_wins"] == 0
        assert hist.record[name]["finished"] == 0
        assert hist.record[name]["wins"] == 0.5


def test_unknown_minutes_or_stat_values_never_poison_the_totals():
    hist = FighterHistory(PROFILES, k=32)
    _update(hist, 1.0, minutes=np.nan, a=STATS, b=STATS)
    assert hist.totals["A"]["minutes"] == 0
    _update(hist, 1.0, a={**STATS, "sig_landed": np.nan}, b=STATS, date=DAY + pd.Timedelta(days=1))
    assert all(np.isfinite(v) for name in "AB" for v in hist.totals[name].values())
    assert hist.totals["A"]["sig_landed"] == pytest.approx(0.0, abs=1e-9)
    assert hist.totals["B"]["sig_landed"] == pytest.approx(20)


def test_each_fighters_stats_land_on_that_fighter_and_unsorted_input_is_refused():
    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-06-01"]),
            "event": ["E1", "E2"],
            "bout": ["A vs. B", "A vs. C"],
            "fighter_a": ["A", "A"],
            "fighter_b": ["B", "C"],
            "result": [1.0, 1.0],
            "method": ["Decision - Unanimous"] * 2,
            "minutes": [15.0, 15.0],
        }
    )
    stats = pd.DataFrame(
        {
            "event": ["E1", "E1", "E2", "E2"],
            "bout": ["A vs. B", "A vs. B", "A vs. C", "A vs. C"],
            "fighter": ["A", "B", "A", "C"],
            **{k: [STATS[k], STATS[k] + 100, 1, 1] for k in STATS},
        }
    )
    _, hist = build_features(fights, stats, PROFILES, 32)
    decay = 2 ** (-(pd.Timestamp("2020-06-01") - pd.Timestamp("2020-01-01")).days / 730)
    assert hist.totals["B"]["sig_landed"] == pytest.approx(120)
    assert hist.totals["A"]["sig_landed"] == pytest.approx(20 * decay + 1)
    assert hist.totals["A"]["sig_absorbed"] == pytest.approx(120 * decay + 1)
    with pytest.raises(ValueError, match="sorted"):
        build_features(fights.iloc[::-1], stats, PROFILES, 32)
    with pytest.raises(ValueError, match="sorted"):
        run_elo(fights.iloc[::-1])


def test_namesakes_in_the_profiles_get_no_height():
    fighters = pd.DataFrame(
        {
            "name": ["Twin", "Twin", "Solo"],
            "height_in": [70.0, 75.0, 68.0],
            "reach_in": [70.0, 75.0, 68.0],
            "dob": pd.Timestamp("1990-01-01"),
        }
    )
    hist = FighterHistory(fighters, 32)
    assert np.isnan(hist.side("Twin", DAY)["height_in"])
    assert hist.side("Solo", DAY)["height_in"] == 68


# --- model and walk-forward -----------------------------------------------------------------------


def test_fit_solves_the_ridge_equations_with_l2_of_five():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 4))
    y = (rng.random(200) < 1 / (1 + np.exp(-X[:, 0]))).astype(float)
    model = fit(X, y)
    Z = X / model.scale
    p = 1 / (1 + np.exp(-Z @ model.coef))
    assert np.abs(Z.T @ (p - y) + 5.0 * model.coef).max() < 1e-6


def test_coefficients_rank_by_size_and_predictions_saturate_late():
    coef = np.zeros(len(FEATURES))
    coef[3], coef[5] = -4.0, 1.0
    model = LogisticModel(np.ones(len(FEATURES)), coef)
    assert coefficients(model).index[0] == FEATURES[3]
    x = np.zeros((1, len(FEATURES)))
    x[0, 0] = 20.0
    big = LogisticModel(np.ones(len(FEATURES)), np.eye(len(FEATURES))[0])
    assert predict(big, x)[0] > 0.999999


def test_walk_forward_refuses_a_first_year_with_no_history():
    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2010-02-01", "2010-03-01"]),
            "fighter_a": "A",
            "fighter_b": "B",
            "result": 1.0,
        }
    )
    with pytest.raises(ValueError, match="before 2010"):
        walk_forward(fights)


# --- scoring --------------------------------------------------------------------------------------


def test_a_certain_prediction_lands_in_the_top_bucket():
    table = calibration_table(np.array([1.0, 0.0]), np.array([1.0, 0.0]))
    assert table.loc["0.9-1.0", "fights"] == 1
    assert table.loc["0.0-0.1", "fights"] == 1


def _picks(events):
    rng = np.random.default_rng(0)
    n = events * 2
    return pd.DataFrame(
        {
            "event": np.repeat([f"E{i}" for i in range(events)], 2),
            "date": pd.Timestamp("2027-01-01"),
            "p_model": rng.uniform(0.2, 0.8, n),
            "p_bench": rng.uniform(0.2, 0.8, n),
            "result": rng.integers(0, 2, n).astype(float),
        }
    )


@pytest.mark.parametrize("events, interval", [(4, False), (5, True)])
def test_interval_needs_five_events(events, interval):
    block = score_live(_picks(events), {"bench": "p_bench"})["bench"]
    assert ("paired_vs_model" in block) is interval


def test_bootstrap_interval_is_reproducible():
    picks = _picks(8)
    assert paired_bootstrap(picks, "p_bench") == paired_bootstrap(picks, "p_bench")


# --- market ---------------------------------------------------------------------------------------


def test_bets_trigger_exactly_at_the_edge_and_losers_cost_one_unit():
    df = pd.DataFrame(
        {
            "fighter_a": ["A1", "A2"],
            "fighter_b": ["B1", "B2"],
            "p_model": [0.75, 0.25],
            "p_market": [0.5, 0.5],
            "dec_a": [2.0, 2.0],
            "dec_b": [2.0, 3.0],
            "result": [0.0, 0.0],
        }
    )
    bets = paper_bets(df, "p_model", min_edge=0.25)
    assert bets["side"].tolist() == ["A1", "B2"]
    assert bets["profit"].tolist() == [-1.0, 2.0]
    assert paper_bets(df, "p_model", min_edge=0.26).empty


def test_repeated_odds_rows_match_a_fight_once():
    scored = pd.DataFrame({"date": [DAY], "fighter_a": ["Ann Lee"], "fighter_b": ["Bo Ray"], "result": [1.0]})
    odds = pd.DataFrame(
        {"date": [DAY, DAY], "red": "Ann Lee", "blue": "Bo Ray", "red_odds": -150.0, "blue_odds": 130.0}
    )
    assert len(attach_odds(scored, odds)) == 1


# --- live picks -----------------------------------------------------------------------------------

NOW = pd.Timestamp("2030-01-05T20:00Z")


def _card(**changes):
    row = {
        "fight_id": "1", "event": "E", "start": NOW + pd.Timedelta(hours=3), "weight_class": "Lightweight",
        "bout_order": 1, "fighter_1": "F001", "fighter_2": "F002", "ml_1": -150.0, "ml_2": 130.0,
        "state": "pre",
    }  # fmt: skip
    return pd.DataFrame([{**row, **changes}])


@pytest.fixture(scope="module")
def tables():
    fights, stats, profiles = _sim(years=6)
    fights = fights.assign(weight_class="Flyweight Bout")
    fights.loc[fights.index[:40:4], "result"] = 0.5
    return {"fights": fights, "fight_stats": stats, "fighters": profiles}


@pytest.fixture(scope="module")
def lm(tables) -> LiveModel:
    return train_live(tables)


def test_a_card_opens_only_while_more_than_five_minutes_remain_and_every_bout_is_still_pre():
    def cards(offset, state):
        return _card(start=NOW + offset, state=state)

    assert not open_bouts(cards(pd.Timedelta(minutes=5), "pre"), NOW).iloc[0]
    assert open_bouts(cards(pd.Timedelta(minutes=5, seconds=1), "pre"), NOW).iloc[0]
    assert not open_bouts(cards(pd.Timedelta(hours=2), "in"), NOW).iloc[0]
    assert not open_bouts(cards(pd.Timedelta(hours=2), "post"), NOW).iloc[0]


def test_training_skips_draws(tables, lm):
    decisive = (tables["fights"]["result"] != 0.5).sum()
    assert decisive < len(tables["fights"])
    assert lm.n_fights == decisive


def test_contributions_add_up_to_the_log_odds_even_for_unknown_fighters(lm):
    p, _, contrib = lm.matchup("Nobody One", "Nobody Two", pd.Timestamp("2030-01-06"))
    assert contrib.index.tolist() == FEATURES
    assert np.isfinite(contrib).all()
    assert contrib.sum() == pytest.approx(np.log(p / (1 - p)))


def test_picks_carry_elo_for_fighter_one_and_know_who_has_fought(lm):
    card = _card(fighter_2="Nobody Real")
    pick = make_picks(card, lm, NOW).iloc[0]
    assert pick["p_elo_1"] == pytest.approx(lm.hist.elo.win_prob("F001", "Nobody Real"))
    assert pick["p_elo_1"] != pytest.approx(0.5)
    assert bool(pick["known_1"]) is True
    assert bool(pick["known_2"]) is False


def test_picks_swap_cleanly_with_the_corners(lm):
    one = make_picks(_card(), lm, NOW).iloc[0]
    two = make_picks(_card(fighter_1="F002", fighter_2="F001", ml_1=130.0, ml_2=-150.0), lm, NOW).iloc[0]
    assert one["p_1"] + two["p_1"] == pytest.approx(1)
    assert one["p_elo_1"] + two["p_elo_1"] == pytest.approx(1)
    assert one["p_market_1"] + two["p_market_1"] == pytest.approx(1)


@pytest.mark.parametrize("ml_1, ml_2", [(0.0, 130.0), (-150.0, 0.0), (np.nan, 130.0), (-150.0, np.nan)])
def test_a_missing_or_zero_line_gives_no_market_probability(lm, ml_1, ml_2):
    assert np.isnan(make_picks(_card(ml_1=ml_1, ml_2=ml_2), lm, NOW).iloc[0]["p_market_1"])


def test_reasons_quote_the_strongest_agreeing_features_in_order():
    from ufc_analyzer.live import REASONS

    coef = pd.Series({f: float(REASONS[f][0]) if f in REASONS else 1.0 for f in FEATURES})
    coef["ctrl_share_diff"] = -1.0  # wrong sign for its wording, so it is never quoted
    contrib = pd.Series(0.0, index=FEATURES)
    contrib[["elo_logit", "reach_in_diff", "height_in_diff", "sig_landed_pm_diff", "ctrl_share_diff"]] = [
        0.9, 0.5, 0.3, 0.01, 0.8,
    ]  # fmt: skip
    contrib[["age_diff", "td_per15_diff", "sub_att_per15_diff", "kd_per15_diff"]] = [-0.6, -0.4, -0.3, -0.01]
    model = LogisticModel(np.ones(len(FEATURES)), coef.to_numpy())
    assert reasons(model, contrib, n=2) == ("higher Elo; longer reach", "younger; more takedowns")
    assert reasons(model, contrib, n=9) == (
        "higher Elo; longer reach; taller",
        "younger; more takedowns; more submission attempts",
    )


def _log(p_1=0.7, start="2030-01-05 22:00:00+00:00"):
    return pd.DataFrame(
        {"fighter_1": ["Ann"], "fighter_2": ["Bob"], "start": [pd.Timestamp(start)], "p_1": [p_1]}
    )


def _results(day, result=1.0, a="Ann", b="Bob"):
    return pd.DataFrame({"date": [pd.Timestamp(day)], "fighter_a": [a], "fighter_b": [b], "result": [result]})


def test_a_coin_flip_pick_for_fighter_one_counts_as_right_when_fighter_one_wins():
    after = NOW + pd.Timedelta(days=1)
    assert grade(_log(0.5), _results("2030-01-05"), after)["status"].tolist() == ["won"]
    assert grade(_log(0.5), _results("2030-01-05", 0.0), after)["status"].tolist() == ["lost"]


def test_results_match_up_to_two_days_either_side_of_the_start():
    for day in ("2030-01-03", "2030-01-07"):
        assert grade(_log(), _results(day), NOW + pd.Timedelta(days=4))["status"].tolist() == ["won"]
    assert grade(_log(), _results("2030-01-08"), NOW + pd.Timedelta(days=9))["status"].tolist() == [
        "no result"
    ]


def test_an_unmatched_bout_is_no_result_only_after_three_full_days():
    start = pd.Timestamp("2030-01-05 22:00:00+00:00")
    other = _results("2030-01-05", a="X", b="Y")  # snapshot already covers the bout day
    almost = grade(_log(), other, start + pd.Timedelta(days=3) - pd.Timedelta(seconds=1))
    exactly = grade(_log(), other, start + pd.Timedelta(days=3))
    assert almost["status"].tolist() == ["pending"]
    assert exactly["status"].tolist() == ["no result"]
