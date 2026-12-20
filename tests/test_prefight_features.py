import pandas as pd
import pytest

from ufc_analyzer.features import FEATURES, LABELS, TOTALS, FighterHistory, build_features

PROFILES = pd.DataFrame(columns=["name", "height_in", "reach_in", "dob"])
STATS_A = {
    "sig_landed": 20,
    "sig_attempted": 30,
    "td_landed": 2,
    "td_attempted": 4,
    "sub_att": 3,
    "kd": 1,
    "ctrl_sec": 30,
}
STATS_B = {
    "sig_landed": 10,
    "sig_attempted": 25,
    "td_landed": 1,
    "td_attempted": 3,
    "sub_att": 1,
    "kd": 1,
    "ctrl_sec": 15,
}


def test_debut_diff_marks_fighters_without_a_prior_ufc_fight():
    hist = FighterHistory(PROFILES, k=32)
    first = pd.Timestamp("2024-01-01")
    second = first + pd.Timedelta(days=30)
    assert "debut_diff" in FEATURES
    assert "debut" in LABELS["debut_diff"].lower()
    assert hist.side("A", first)["debut"] == 1
    assert hist.features("A", "B", first)["debut_diff"] == 0

    hist.update("A", "B", 0.0, first, "Decision - Unanimous", 15.0, None, None)
    assert hist.side("A", second)["debut"] == 0
    assert hist.features("A", "C", second)["debut_diff"] == -1
    assert hist.features("C", "A", second)["debut_diff"] == 1


def test_one_minute_of_stats_is_shrunk_toward_fifteen_prior_minutes():
    hist = FighterHistory(PROFILES, k=32)
    first = pd.Timestamp("2024-01-01")
    expected = {
        "sig_landed_pm": (20 + 15 * 4) / 16,
        "sig_absorbed_pm": (10 + 15 * 4) / 16,
        "td_per15": (2 * 15 + 15 * 1.5) / 16,
        "kd_per15": (1 * 15 + 15 * 0.3) / 16,
        "sub_att_per15": (3 * 15 + 15 * 0.5) / 16,
        "ctrl_share": (30 / 60 + 15 * 0.2) / 16,
    }
    priors = {
        "sig_landed_pm": 4,
        "sig_absorbed_pm": 4,
        "td_per15": 1.5,
        "kd_per15": 0.3,
        "sub_att_per15": 0.5,
        "ctrl_share": 0.2,
    }
    debut = hist.side("A", first)
    assert {key: debut[key] for key in priors} == pytest.approx(priors)

    hist.update("A", "B", 1.0, first, "KO/TKO", 1.0, STATS_A, STATS_B)
    side = hist.side("A", first + pd.Timedelta(days=1))
    assert {key: side[key] for key in expected} == pytest.approx(expected)


@pytest.mark.parametrize("fought", [False, True])
def test_zero_attempts_return_accuracy_and_defence_priors(fought):
    hist = FighterHistory(PROFILES, k=32)
    first = pd.Timestamp("2024-01-01")
    if fought:
        zero_stats = dict.fromkeys(STATS_A, 0)
        hist.update("A", "B", 1.0, first, "KO/TKO", 1.0, zero_stats, zero_stats)

    priors = {"sig_accuracy": 0.45, "sig_defence": 0.55, "td_accuracy": 0.40, "td_defence": 0.60}
    side = hist.side("A", first + pd.Timedelta(days=1))
    assert {key: side[key] for key in priors} == pytest.approx(priors)


def test_sparse_accuracy_and_defence_use_prior_attempts_in_either_corner():
    hist = FighterHistory(PROFILES, k=32)
    first = pd.Timestamp("2024-01-01")
    second = first + pd.Timedelta(days=1)
    hist.update("A", "B", 1.0, first, "KO/TKO", 1.0, STATS_A, STATS_B)
    expected = {
        "sig_accuracy": (20 + 50 * 0.45) / (30 + 50),
        "sig_defence": 1 - (10 + 50 * 0.45) / (25 + 50),
        "td_accuracy": (2 + 5 * 0.40) / (4 + 5),
        "td_defence": 1 - (1 + 5 * 0.40) / (3 + 5),
    }
    side = hist.side("A", second)
    assert {key: side[key] for key in expected} == pytest.approx(expected)

    forward = hist.features("A", "C", second)
    reverse = hist.features("C", "A", second)
    debut = hist.side("C", second)
    for key, value in expected.items():
        assert forward[f"{key}_diff"] == pytest.approx(value - debut[key])
        assert reverse[f"{key}_diff"] == -forward[f"{key}_diff"]


def test_update_decays_every_stat_total_and_keeps_career_record():
    hist = FighterHistory(PROFILES, k=32)
    first = pd.Timestamp("2020-01-01")
    second = first + pd.Timedelta(days=730)
    third = second + pd.Timedelta(days=365)
    hist.update("A", "B", 1.0, first, "KO/TKO", 1.0, STATS_A, STATS_B)
    original = hist.totals["A"].copy()
    assert all(original[key] > 0 for key in TOTALS)
    hist.side("A", second)
    assert hist.totals["A"] == original

    hist.update("A", "B", 0.0, second, "KO/TKO", 1.0, STATS_A, STATS_B)
    assert hist.totals["A"] == pytest.approx({key: 1.5 * original[key] for key in TOTALS})

    hist.update("A", "B", 0.5, third, "Decision - Majority", 15.0, None, None)
    assert hist.totals["A"] == pytest.approx({key: 1.5 * 2 ** (-365 / 730) * original[key] for key in TOTALS})
    assert hist.record["A"] == {"fights": 3, "wins": 1.5, "finish_wins": 1, "finished": 1}


@pytest.mark.parametrize("changed_stat", [None, "sig", "td"])
def test_perturbing_a_fight_only_changes_features_after_that_date(changed_stat):
    # A fights twice on the same date so a sequential update would leak within the card.
    fights = pd.DataFrame(
        [
            ("2024-01-01", "First card", "A vs B", "A", "B", 1.0),
            ("2024-02-01", "Second card", "A vs C", "A", "C", 0.0),
            ("2024-02-01", "Second card", "A vs D", "A", "D", 1.0),
            ("2024-03-01", "Third card", "A vs E", "A", "E", 0.5),
        ],
        columns=["date", "event", "bout", "fighter_a", "fighter_b", "result"],
    ).assign(method="Decision - Unanimous", minutes=15.0)
    fights["date"] = pd.to_datetime(fights["date"])
    stats = pd.DataFrame(
        [
            dict(event=fight.event, bout=fight.bout, fighter=fighter, **totals)
            for fight in fights.itertuples()
            for fighter, totals in ((fight.fighter_a, STATS_A), (fight.fighter_b, STATS_B))
        ]
    )
    baseline, _ = build_features(fights, stats, PROFILES, k=32)

    for fight in fights.itertuples():
        changed = fights.copy()
        changed_stats = stats.copy()
        if changed_stat:
            changed_stats.loc[stats["bout"] == fight.bout, f"{changed_stat}_landed"] += 1
        else:
            changed.loc[fight.Index, "result"] = float(fight.result != 1)
        rebuilt, _ = build_features(changed, changed_stats, PROFILES, k=32)

        through_date = fights["date"] <= fight.date
        pd.testing.assert_frame_equal(
            baseline.loc[through_date], rebuilt.loc[through_date], check_exact=True, obj=fight.bout
        )
        if not through_date.all():
            before, after = baseline.loc[~through_date], rebuilt.loc[~through_date]
            if changed_stat:
                for measure in ("accuracy", "defence"):
                    key = f"{changed_stat}_{measure}_diff"
                    assert not before[key].equals(after[key]), (fight.bout, key)
            else:
                assert not before.equals(after), fight.bout
