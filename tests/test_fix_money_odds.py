import pandas as pd
import pytest

from ufc_analyzer.market import attach_odds


def test_attach_odds_prefers_exact_then_nearest_and_keeps_scored_order():
    scored = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-03", "2020-01-03", "2020-01-07", "2020-01-10"]),
            "fighter_a": ["Ann", "Cal", "Ann", "Ann"],
            "fighter_b": ["Bo", "Dee", "Bo", "Bo"],
        },
        index=[8, 9, 4, 4],
    )
    odds = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-05", "2020-01-06", "2020-01-03"]),
            "red": ["Ann", "Ann", "Ann", "Bo", "Cal"],
            "blue": ["Bo", "Bo", "Bo", "Ann", "Dee"],
            "red_odds": [100, 110, 120, -150, 125],
            "blue_odds": [-120, -130, -140, 130, -145],
        }
    )

    matched = attach_odds(scored, odds, max_days=2)
    pd.testing.assert_frame_equal(matched, attach_odds(scored, odds.iloc[::-1], max_days=2))

    assert matched["fighter_a"].tolist() == ["Ann", "Cal", "Ann"]
    assert matched["dec_a"].tolist() == pytest.approx([2.1, 2.25, 2.3])
    assert matched["dec_b"].tolist() == pytest.approx([1 + 100 / 130, 1 + 100 / 145, 1 + 100 / 150])


@pytest.mark.parametrize("dates", [["2020-01-03", "2020-01-03"], ["2020-01-02", "2020-01-04"]])
@pytest.mark.parametrize("mirrored_ann_odds", [130, 135])
def test_attach_odds_accepts_identical_mirrored_ties_and_rejects_conflicts(dates, mirrored_ann_odds):
    scored = pd.DataFrame({"date": pd.to_datetime(["2020-01-03"]), "fighter_a": ["Ann"], "fighter_b": ["Bo"]})
    odds = pd.DataFrame(
        {
            "date": pd.to_datetime([*dates, "2020-01-05"]),
            "red": ["Ann", "Bo", "Ann"],
            "blue": ["Bo", "Ann", "Bo"],
            "red_odds": [130, -150, 100],
            "blue_odds": [-150, mirrored_ann_odds, -120],
        }
    )

    matched = attach_odds(scored, odds, max_days=2)
    pd.testing.assert_frame_equal(matched, attach_odds(scored, odds.iloc[::-1], max_days=2))

    if mirrored_ann_odds == 130:
        assert matched["dec_a"].tolist() == pytest.approx([2.3])
        assert matched["dec_b"].tolist() == pytest.approx([1 + 100 / 150])
    else:
        assert matched.empty
