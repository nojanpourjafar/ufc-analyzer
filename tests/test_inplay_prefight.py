import numpy as np
import pandas as pd

from ufc_analyzer.features import TOTALS
from ufc_analyzer.inplay_prefight import VARIANTS, attach, candidate, prefight_logits


def tables():
    rng = np.random.default_rng(0)
    names = [f"Fighter {c}" for c in "ABCDEFGH"]
    rows, stats = [], []
    for year in range(2008, 2013):
        for card in range(6):
            order = rng.permutation(names)
            for i in range(4):
                a, b = sorted(order[2 * i : 2 * i + 2])
                row = {
                    "date": pd.Timestamp(year, card + 1, 1),
                    "event": f"E{year}-{card}",
                    "bout": f"{a} vs. {b}",
                    "fighter_a": a,
                    "fighter_b": b,
                    "result": float(rng.integers(2)),
                    "method": "Decision - Unanimous",
                    "minutes": 15.0,
                }
                rows.append(row)
                for who in (a, b):
                    stat = {k: float(rng.integers(5, 20)) for k in TOTALS}
                    stats.append({"event": row["event"], "bout": row["bout"], "fighter": who, **stat})
    fighters = pd.DataFrame(
        {
            "name": names,
            "height_in": rng.normal(70, 3, 8),
            "reach_in": rng.normal(72, 3, 8),
            "dob": [pd.Timestamp(1980 + i, 1, 1) for i in range(8)],
        }
    )
    return pd.DataFrame(rows), pd.DataFrame(stats), fighters


def logits(fights, stats, fighters):
    return prefight_logits(fights, stats, fighters, first_year=2009)


def test_no_forecast_moves_when_that_day_or_later_changes():
    fights, stats, fighters = tables()
    cut = pd.Timestamp(2011, 3, 1)
    late = (fights.date >= cut).to_numpy()
    changed, changed_stats = fights.copy(), stats.copy()
    changed.loc[late, "result"] = 1 - changed.loc[late, "result"]
    late_stats = changed_stats.event.isin(fights.event[late])
    changed_stats.loc[late_stats, "sig_landed"] += 40
    before, after = logits(fights, stats, fighters), logits(changed, changed_stats, fighters)
    upto = (fights.date <= cut).to_numpy()
    assert np.array_equal(before[upto], after[upto], equal_nan=True)
    assert not np.array_equal(before[~upto], after[~upto])
    assert np.isnan(before[fights.date.dt.year < 2009]).all()
    assert np.isfinite(before[fights.date.dt.year >= 2009]).all()


def test_swapping_corners_mirrors_the_forecast():
    fights, stats, fighters = tables()
    swapped = fights.assign(fighter_a=fights.fighter_b, fighter_b=fights.fighter_a, result=1 - fights.result)
    np.testing.assert_allclose(
        logits(swapped, stats, fighters), -logits(fights, stats, fighters), atol=1e-9, equal_nan=True
    )


def test_attach_orients_to_the_row_and_keeps_every_row():
    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2001-01-01", "1998-01-01"]),
            "fighter_a": ["José A", "Old A"],
            "fighter_b": ["Bo B", "Old B"],
        }
    )
    rows = pd.DataFrame(
        {
            "date": ["2001-01-01", "2001-01-01", "1998-01-01", "2001-01-02"],
            "a": ["Jose A", "Bo B", "Old A", "Jose A"],
            "b": ["Bo B", "Jose A", "Old B", "Bo B"],
        }
    )
    out = attach(rows, fights, np.array([0.7, np.nan]))
    assert out.pre.tolist() == [0.7, -0.7, 0.0, 0.0]
    assert out.pre_status.tolist() == ["forecast", "forecast", "before_first_year", "unmatched"]


def test_every_variant_mirrors_when_the_corners_swap():
    rng = np.random.default_rng(1)
    size = 200
    frame = pd.DataFrame(
        {
            "x": list(rng.normal(size=(size, 22))),
            "pre": rng.normal(size=size),
            "n": rng.integers(1, 3, size),
            "total": 3,
            "y": rng.integers(2, size=size).astype(float),
        }
    )
    swapped = frame.assign(x=[-v for v in frame.x], pre=-frame.pre)
    for name in VARIANTS:
        predict = candidate(name)
        np.testing.assert_allclose(predict(frame, swapped), 1 - predict(frame, frame), atol=1e-12)
