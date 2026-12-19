import pandas as pd

from ufc_analyzer.features import build_features


def test_flipping_a_result_only_changes_features_after_that_date():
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
    stats = pd.DataFrame(columns=["event", "bout", "fighter"])
    fighters = pd.DataFrame(columns=["name", "height_in", "reach_in", "dob"])
    baseline, _ = build_features(fights, stats, fighters, k=32)

    for fight in fights[fights["result"].isin([0, 1])].itertuples():
        changed = fights.copy()
        changed.loc[fight.Index, "result"] = 1 - fight.result
        rebuilt, _ = build_features(changed, stats, fighters, k=32)

        through_date = fights["date"] <= fight.date
        pd.testing.assert_frame_equal(
            baseline.loc[through_date], rebuilt.loc[through_date], check_exact=True, obj=fight.bout
        )
        assert not baseline.loc[~through_date].equals(rebuilt.loc[~through_date]), fight.bout
