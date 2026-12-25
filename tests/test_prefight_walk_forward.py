"""Walk-forward predictions respect both the annual fit and the bout date."""

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer.backtest import walk_forward
from ufc_analyzer.features import FEATURES
from ufc_analyzer.model import PREFIGHT_L2, fit, predict, walk_forward_model


@pytest.fixture
def fights():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2019-12-31", "2020-01-01", "2020-01-01", "2020-07-01", "2021-01-01", "2021-08-01"]
            ),
            "fighter_a": "A",
            "fighter_b": ["B", "B", "C", "B", "B", "C"],
            "result": [1.0, 1.0, 0.5, 1.0, 0.0, 0.0],
        }
    )


def test_elo_tunes_each_fold_on_prior_years_and_predicts_before_the_card(fights):
    scored = walk_forward(fights, ks=(16, 96), first_year=2020).set_index("date")
    # One debut gives identical loss at either K. The 2020 wins then reward
    # the higher K, but only when the next annual fold chooses its K.
    assert scored["k"].tolist() == [16, 16, 96, 96]
    for date in scored.index:
        changed = fights.copy()
        suffix = changed["date"] >= date
        changed.loc[suffix, "result"] = 1 - changed.loc[suffix, "result"]
        rescored = walk_forward(changed, ks=(16, 96), first_year=2020).set_index("date")
        pd.testing.assert_frame_equal(scored.loc[:date, ["p_a", "k"]], rescored.loc[:date, ["p_a", "k"]])


@pytest.mark.parametrize("year", [2020, 2021])
def test_model_fold_matches_fit_on_only_prior_decisive_rows(fights, year):
    features = pd.DataFrame(1.0, index=fights.index, columns=FEATURES)
    features.loc[2, FEATURES[0]] = 50.0  # Make the draw distinctive if incorrectly included.
    dates = fights["date"]
    held_out = dates.dt.year == year
    history = (dates < pd.Timestamp(year, 1, 1)) & (fights["result"] != 0.5)
    prior_fit = fit(features.loc[history].to_numpy(), fights.loc[history, "result"].to_numpy(), PREFIGHT_L2)
    expected = predict(prior_fit, features.loc[held_out].to_numpy())
    actual = walk_forward_model(fights, features, first_year=2020)
    np.testing.assert_allclose(actual[held_out], expected)
