import numpy as np
import pandas as pd

from ufc_analyzer.inplay import features
from ufc_analyzer.inplay_compare import walk_forward
from ufc_analyzer.inplay_rounds import COL, GROUPS, PAIRS, attach, candidate, round_table, scorecard

ALL = tuple(GROUPS)


def data(fights=40):
    """Synthetic five-round fights over four years: a raw stats table and matching forecast rows."""
    rng = np.random.default_rng(0)
    stats, rows = [], []
    for i in range(fights):
        event, finish, y, m = f"E{i}", 5, float(i % 2), 2 if i % 4 < 2 else 1
        priors = rng.normal(size=(2, 6))
        base = []
        for n in range(1, finish + 1):
            pair = []
            for who in "AB":
                landed = rng.integers(0, 30, len(PAIRS))
                row = {
                    "EVENT": event,
                    "BOUT": f"A{i} vs. B{i}",
                    "ROUND": f"Round {n}",
                    "FIGHTER": who + str(i),
                }
                row |= {s: f"{v} of {v + 3}" for s, v in zip(PAIRS, landed)}
                row |= {
                    "KD": rng.integers(0, 2),
                    "SUB.ATT": 1,
                    "REV.": 0,
                    "CTRL": f"1:{rng.integers(10, 59)}",
                }
                stats.append(row)
                pair.append(rng.integers(0, 20, 7))
            base.append(pair[0] - pair[1])
            if n < finish:
                x, c = features(*priors, base, 5)
                rows.append(
                    {"date": f"{2010 + i * 4 // fights}-01-{i % 28 + 1:02}", "event": event, "a": f"A{i}",
                     "b": f"B{i}", "n": n, "total": 5, "x": x, "c": c, "y": y, "m": m, "finish": finish}
                )  # fmt: skip
    return pd.DataFrame(stats), pd.DataFrame(rows)


def swapped(frame):
    out = frame.rename(columns={"a": "b", "b": "a"}).copy()
    out["x"] = pd.Series([-x for x in frame.x], index=frame.index, dtype=object)
    out["y"] = 1 - frame.y
    return out


def test_parsing_and_corner_order():
    stats, rows = data(4)
    frame = attach(rows, round_table(stats))
    first = stats.iloc[:2]
    head = [int(v.split()[0]) for v in first.HEAD]
    assert frame.r[0][0, :, COL["head_l"]].tolist() == head
    assert frame.r[0].shape == (1, 2, len(COL))


def test_swapping_corners_mirrors_features_and_probability():
    stats, rows = data()
    table = round_table(stats)
    frame, mirror = attach(rows, table), attach(swapped(rows), table)
    for name in ALL:
        np.testing.assert_allclose(np.stack(mirror[f"f_{name}"]), -np.stack(frame[f"f_{name}"]), atol=1e-12)
    past = frame.date < "2013"
    for spec in ({"judge": True}, {"kind": "per_round"}, {"kind": "tanh", "l2": 20}):
        predict = candidate(ALL if "kind" not in spec else ("share",), **spec)
        p, q = predict(frame[past], frame[~past]), predict(frame[past], mirror[~past])
        np.testing.assert_allclose(p, 1 - q, atol=1e-9)


def test_no_future_leakage():
    stats, rows = data()
    frame = attach(rows, round_table(stats))
    # Rewrite every round after the first, and every outcome column.
    later = stats.ROUND != "Round 1"
    changed = stats.copy()
    changed.loc[later, "HEAD"] = "99 of 99"
    changed.loc[later, "KD"] = 9
    after = attach(rows.assign(finish=2, m=0, y=1 - rows.y), round_table(changed))
    one = frame.n == 1
    for name in ALL:
        np.testing.assert_array_equal(np.stack(frame[f"f_{name}"][one]), np.stack(after[f"f_{name}"][one]))
    # Forecasts for a year ignore that year's outcomes and everything dated after it.
    predict = candidate(("share", "trend"), judge=True)
    other = frame.copy()
    later_year = other.date >= "2012"
    other.loc[later_year, ["y", "m", "finish"]] = [0, 0, 1]
    year = frame.date.str.startswith("2012")
    np.testing.assert_array_equal(
        walk_forward(frame, predict, [2012])[year], walk_forward(other, predict, [2012])[year]
    )


def test_missing_extra_columns_still_scored():
    stats, rows = data()
    stats.loc[(stats.EVENT == "E39") & (stats.ROUND == "Round 2"), "GROUND"] = "---"
    frame = attach(rows, round_table(stats))
    hit = frame[frame.event == "E39"]
    assert [r is None for r in hit.r] == [False, True, True, True]
    assert not np.stack(hit.f_share)[1:].any()
    past = frame.date < "2013"
    assert np.isfinite(candidate(ALL, judge=True)(frame[past], frame[~past])).all()


def test_scorecard_counts_remaining_rounds():
    np.testing.assert_allclose(scorecard([1, 1], 3), [2, 0.5])
    np.testing.assert_allclose(scorecard([1, 1], 5), [2, 7 / 8 - 0.5])
    np.testing.assert_allclose(scorecard([1, 0], 3), [0, 0])
