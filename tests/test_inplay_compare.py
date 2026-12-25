import numpy as np
import pandas as pd
import pytest

from ufc_analyzer.inplay_compare import baseline, compare, walk_forward


def frame():
    rng = np.random.default_rng(0)
    rows = []
    for year in range(2008, 2013):
        for i in range(60):
            x = rng.normal(size=2)
            y = float(rng.random() < 1 / (1 + np.exp(-2 * x[0])))
            rows.append(
                {"date": f"{year}-03-{i % 20 + 1:02}", "n": i % 2 + 1, "x": x, "y": y, "m": 2, "finish": 3}
            )
    return pd.DataFrame(rows)


def test_each_year_sees_only_earlier_years_and_no_outcomes():
    def predict(past, now):
        year = now.date.str[:4].iloc[0]
        assert (past.date < year).all()
        assert not {"y", "m", "finish"} & set(now.columns)
        return np.full(len(now), 0.5)

    f = frame()
    p = walk_forward(f, predict, range(2010, 2012))
    assert set(f.date[~np.isnan(p)].str[:4]) == {"2010", "2011"}


def test_changing_a_later_result_moves_no_earlier_prediction():
    f = frame()
    g = f.copy()
    late = g.date >= "2012"
    g.loc[late, "y"] = 1 - g.loc[late, "y"]
    assert np.array_equal(
        walk_forward(f, baseline, range(2010, 2013)),
        walk_forward(g, baseline, range(2010, 2013)),
        equal_nan=True,
    )


def test_a_model_ties_itself_and_noise_loses():
    f = frame()
    assert compare(f, baseline, range(2010, 2013))["all"]["loss"] == 0
    worse = compare(f, lambda past, now: np.full(len(now), 0.5), range(2010, 2013))
    assert worse["all"]["n"] == 180 and worse["1"]["n"] == 90
    assert worse["all"]["loss_ci"][0] > 0


def test_a_candidate_cannot_skip_rows():
    with pytest.raises(ValueError):
        compare(frame(), lambda past, now: np.full(len(now), np.nan), range(2010, 2013))
