"""Offline tests for the richer pieces: parsing, pre-fight features, the model and the market maths."""

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer.data import fight_minutes, parse_odds_arff, to_fight_stats, to_fighters
from ufc_analyzer.features import FEATURES, build_features
from ufc_analyzer.market import american_to_decimal, attach_odds, name_key, no_vig_prob, paper_bets
from ufc_analyzer.model import fit, predict, walk_forward_model


@pytest.mark.parametrize(
    "rnd, time, fmt, expected",
    [
        (1, "4:30", "3 Rnd (5-5-5)", 4.5),
        (3, "5:00", "3 Rnd (5-5-5)", 15.0),
        (2, "1:00", "1 Rnd + OT (12-3)", 13.0),
        (2, "2:00", "No Time Limit", 7.0),  # unknown lengths count as 5 minutes
    ],
)
def test_fight_minutes(rnd, time, fmt, expected):
    assert fight_minutes(rnd, time, fmt) == pytest.approx(expected)
    assert np.isnan(fight_minutes(np.nan, "1:00", fmt))


def test_to_fight_stats_sums_rounds_and_parses_x_of_y():
    raw = pd.DataFrame(
        {
            "EVENT": ["E", "E", "E"],
            "BOUT": ["A vs. B"] * 3,
            "ROUND": ["Round 1", "Round 2", "Round 1"],
            "FIGHTER": ["A", "A", "B"],
            "KD": ["1", "0", "0"],
            "SIG.STR.": ["10 of 20", "5 of 10", "3 of 9"],
            "TD": ["1 of 2", "0 of 1", "0 of 0"],
            "SUB.ATT": ["0", "1", "0"],
            "CTRL": ["1:30", "0:30", "--"],
        }
    )
    s = to_fight_stats(raw).set_index("fighter")
    assert s.loc[
        "A", ["kd", "sig_landed", "sig_attempted", "td_landed", "td_attempted", "sub_att"]
    ].tolist() == [1, 15, 30, 1, 3, 1]
    assert s.loc["A", "ctrl_sec"] == 120
    assert np.isnan(s.loc["B", "ctrl_sec"])


def test_to_fighters_converts_inches_and_drops_ambiguous_names():
    tott = pd.DataFrame(
        {
            "FIGHTER": ["Amy A", "Dup D", "Dup D"],
            "HEIGHT": ["5' 11\"", "6' 0\"", "--"],
            "REACH": ['72"', "--", "--"],
            "STANCE": ["Orthodox", "", ""],
            "DOB": ["Jul 13, 1990", "--", "--"],
        }
    )
    f = to_fighters(tott)
    assert f["name"].tolist() == ["Amy A"]
    assert f.loc[0, ["height_in", "reach_in"]].tolist() == [71, 72]
    assert f.loc[0, "dob"] == pd.Timestamp("1990-07-13")


def test_parse_odds_arff_handles_escaped_quotes():
    text = """@RELATION odds
@ATTRIBUTE R_fighter STRING
@ATTRIBUTE B_fighter STRING
@ATTRIBUTE R_odds REAL
@ATTRIBUTE B_odds REAL
@ATTRIBUTE date STRING
@ATTRIBUTE Winner STRING
@DATA
'Sean O\\'Malley','Amy A',-200.0,170.0,3/14/2020,Red
'X','Y',?,?,3/14/2020,Blue
"""
    o = parse_odds_arff(text)
    assert len(o) == 1  # rows without odds are dropped
    assert o.loc[0, "red"] == "Sean O'Malley"
    assert o.loc[0, ["red_odds", "blue_odds"]].tolist() == [-200, 170]


def _sim(fighters=80, years=6, per_year=500, seed=1):
    """Fighters with fixed skill; stats and results both follow skill, so features should carry signal."""
    rng = np.random.default_rng(seed)
    names = [f"F{i:03d}" for i in range(fighters)]
    skill = dict(zip(names, rng.normal(0, 1, fighters)))
    fights, stats = [], []
    for yr in range(years):
        for n in range(per_year):
            a, b = sorted(rng.choice(names, 2, replace=False))
            win = float(rng.random() < 1 / (1 + np.exp(-1.5 * (skill[a] - skill[b]))))
            date = pd.Timestamp(2005 + yr, 1, 1) + pd.Timedelta(days=n // 8)
            ev, bout = f"E{yr}-{n}", f"{a} vs. {b}"
            fights.append(
                (date, ev, bout, a, b, win, "KO/TKO" if n % 3 == 0 else "Decision - Unanimous", 15.0)
            )
            for me, opp in ((a, b), (b, a)):
                landed = max(0, int(rng.normal(40 + 10 * (skill[me] - skill[opp]), 8)))
                stats.append((ev, bout, me, 0, landed, landed * 2, 1, 2, 0, 60.0))
    fights = pd.DataFrame(
        fights, columns=["date", "event", "bout", "fighter_a", "fighter_b", "result", "method", "minutes"]
    )
    stats = pd.DataFrame(
        stats,
        columns=[
            "event",
            "bout",
            "fighter",
            "kd",
            "sig_landed",
            "sig_attempted",
            "td_landed",
            "td_attempted",
            "sub_att",
            "ctrl_sec",
        ],
    )
    profiles = pd.DataFrame(
        {"name": names, "height_in": 70.0, "reach_in": 72.0, "dob": pd.Timestamp("1990-01-01")}
    )
    return fights, stats, profiles


def test_features_only_use_earlier_fights():
    fights, stats, profiles = _sim(years=3)
    X, _ = build_features(fights, stats, profiles, k=32)
    # flip every result in the last year: features for earlier fights must not move
    changed = fights.copy()
    late = changed["date"].dt.year == changed["date"].dt.year.max()
    changed.loc[late, "result"] = 1 - changed.loc[late, "result"]
    X2, _ = build_features(changed, stats, profiles, k=32)
    pd.testing.assert_frame_equal(X[~late], X2[~late])
    # a debut has no history: no record-based or per-minute features
    first = X.iloc[0]
    assert (
        first["elo_logit"] == 0
        and np.isnan(first["sig_landed_pm_diff"])
        and np.isnan(first["form_last3_diff"])
    )


def test_model_is_symmetric_and_beats_coin_flip_walk_forward():
    fights, stats, profiles = _sim()
    X, _ = build_features(fights, stats, profiles, k=32)
    p = walk_forward_model(fights, X, first_year=2008)
    scored = fights["date"].dt.year >= 2008
    assert np.isnan(p[~scored]).all() and not np.isnan(p[scored]).any()
    y = fights["result"].to_numpy()[scored]
    log_loss = -np.mean(y * np.log(p[scored]) + (1 - y) * np.log(1 - p[scored]))
    assert log_loss < np.log(2) - 0.02

    Xv = X[FEATURES].to_numpy(float)
    model = fit(Xv[:1000], fights["result"].to_numpy()[:1000])
    np.testing.assert_allclose(predict(model, Xv[1000:1010]), 1 - predict(model, -Xv[1000:1010]))


def test_odds_maths():
    np.testing.assert_allclose(american_to_decimal([-150, 130, 100]), [1 + 100 / 150, 2.3, 2.0])
    p = no_vig_prob(np.array([1.5]), np.array([2.6]))
    assert 0.5 < p[0] < 1 / 1.5  # the margin is shared out, so the favourite drops below its raw 1/odds
    assert name_key("José  Aldo") == name_key("Jose Aldo") == "josealdo"


def test_attach_odds_matches_either_corner_within_a_day_and_bets_pay_out():
    scored = pd.DataFrame(
        {
            "date": pd.to_datetime(["2015-01-03", "2015-01-03", "2015-05-01"]),
            "fighter_a": ["Amy A", "Cal C", "Eve E"],
            "fighter_b": ["Bob B", "Dan D", "Fay F"],
            "result": [1.0, 0.0, 1.0],
            "p_model": [0.70, 0.30, 0.5],
        }
    )
    odds = pd.DataFrame(
        {
            "date": pd.to_datetime(["2015-01-04", "2015-01-03", "2015-07-01"]),  # last one is too far off
            "red": ["Bob B", "Cal C", "Eve E"],  # Bob is red, so a/b must be swapped back
            "blue": ["Amy A", "Dan D", "Fay F"],
            "red_odds": [-150.0, 100.0, 100.0],
            "blue_odds": [130.0, -120.0, -120.0],
        }
    )
    m = attach_odds(scored, odds)
    assert m["fighter_a"].tolist() == ["Amy A", "Cal C"]
    assert m.loc[0, "dec_a"] == pytest.approx(2.3)  # Amy's odds were in the blue column
    bets = paper_bets(m, "p_model", min_edge=0.05)
    # Amy: model 70% vs market ~42% -> bet Amy at 2.3, she won (+1.3)
    # Cal: model 30% vs market ~48% -> bet Dan at 1.833, Dan won (+0.833)
    assert bets["side"].tolist() == ["Amy A", "Dan D"]
    np.testing.assert_allclose(bets["profit"], [1.3, 100 / 120])
