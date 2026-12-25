"""The pre-fight study: no leakage from later or same-day fights, and exact corner symmetry."""

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer import prefight_study as study
from ufc_analyzer.backtest import live_k
from ufc_analyzer.features import build_features
from ufc_analyzer.model import walk_forward_model

NAMES = [f"F{i:02d}" for i in range(12)]


def make_tables(seed=0):
    rng = np.random.default_rng(seed)
    fights, stats = [], []
    for card in range(60):
        date = pd.Timestamp("2005-01-01") + pd.Timedelta(days=45 * card)
        order = rng.permutation(len(NAMES))
        # The first fighter appears twice on a card, as in the old one-night tournaments.
        pairs = [*order[:8].reshape(4, 2), (order[0], order[8])]
        for n, (i, j) in enumerate(pairs):
            a, b = NAMES[i], NAMES[j]
            event, bout = f"E{card}", f"{a} vs. {b} {n}"
            fights.append(
                {
                    "date": date,
                    "event": event,
                    "bout": bout,
                    "fighter_a": a,
                    "fighter_b": b,
                    "result": rng.choice([0.0, 0.5, 1.0], p=[0.48, 0.04, 0.48]),
                    "method": rng.choice(
                        ["KO/TKO", "Submission", "Decision - Split", "Decision - Unanimous"]
                    ),
                    "minutes": float(rng.uniform(1, 15)),
                    "weight_class": rng.choice(["Lightweight Bout", "Women's Flyweight Bout"]),
                }
            )
            for name in (a, b):
                attempted = int(rng.integers(5, 120))
                stats.append(
                    {
                        "event": event,
                        "bout": bout,
                        "fighter": name,
                        "kd": int(rng.integers(0, 2)),
                        "sig_landed": int(rng.integers(0, attempted)),
                        "sig_attempted": attempted,
                        "td_landed": int(rng.integers(0, 3)),
                        "td_attempted": int(rng.integers(3, 8)),
                        "sub_att": int(rng.integers(0, 3)),
                        "ctrl_sec": float(rng.integers(0, 300)),
                    }
                )
    fighters = pd.DataFrame(
        {
            "name": NAMES,
            "height_in": rng.integers(64, 76, len(NAMES)).astype(float),
            "reach_in": rng.integers(64, 80, len(NAMES)).astype(float),
            "stance": rng.choice(["Orthodox", "Southpaw"], len(NAMES)),
            "dob": pd.Timestamp("1980-01-01") + pd.to_timedelta(rng.integers(0, 3000, len(NAMES)), "D"),
        }
    )
    return {"fights": pd.DataFrame(fights), "fight_stats": pd.DataFrame(stats), "fighters": fighters}


EVERYTHING = study.Spec(
    blocks=(*study.BLOCKS, *study.HALFLIVES), elo=tuple(study.ELO_VARIANTS), l2=10, train_halflife=None
)
SPECS = {
    "frozen": study.FROZEN,
    "everything": EVERYTHING,
    "weighted": study.Spec(train_halflife=4),
    "network": study.Spec(blocks=("layoff",), hidden=3, l2=20),
}


def swap_corners(tables):
    fights = tables["fights"].rename(columns={"fighter_a": "fighter_b", "fighter_b": "fighter_a"})
    return tables | {"fights": fights.assign(result=1 - fights["result"])}


def test_frozen_spec_is_the_product_model():
    tables = make_tables()
    fights = tables["fights"]
    x, _ = build_features(fights, tables["fight_stats"], tables["fighters"], live_k(fights))
    np.testing.assert_allclose(
        study.prefight_probs(tables, 2008), walk_forward_model(fights, x, 2008), rtol=1e-12, equal_nan=True
    )


def test_base_spec_is_the_replaced_model():
    tables = make_tables()
    np.testing.assert_allclose(
        study.probs(tables, study.Spec(), 2008), study.current_probs(tables, 2008), equal_nan=True
    )


@pytest.mark.parametrize("name", SPECS)
def test_swapping_fighters_mirrors_the_probability(name):
    tables = make_tables()
    p = study.probs(tables, SPECS[name], 2008)
    mirrored = study.probs(swap_corners(tables), SPECS[name], 2008)
    scored = ~np.isnan(p)
    assert scored.any() and (scored == ~np.isnan(mirrored)).all()
    # The network is fitted iteratively, so its mirror matches only to optimiser rounding.
    np.testing.assert_allclose(p[scored] + mirrored[scored], 1, atol=1e-6 if SPECS[name].hidden else 1e-9)


@pytest.mark.parametrize("name", SPECS)
def test_same_day_and_later_fights_do_not_change_a_forecast(name):
    tables = make_tables()
    fights = tables["fights"]
    date = fights["date"].iloc[len(fights) * 2 // 3]
    later = (fights["date"] >= date).to_numpy()
    changed = fights.copy()
    changed.loc[later, "result"] = 1 - changed.loc[later, "result"]
    changed.loc[later, "method"] = "KO/TKO"
    changed.loc[later, "minutes"] = 1.0
    stats = tables["fight_stats"].copy()
    hit = stats["event"].isin(fights.loc[later, "event"])
    stats.loc[hit, ["kd", "sig_landed", "td_landed", "ctrl_sec"]] += 1
    before = study.probs(tables, SPECS[name], 2008)
    after = study.probs(tables | {"fights": changed, "fight_stats": stats}, SPECS[name], 2008)
    today = (fights["date"] <= date).to_numpy()
    np.testing.assert_array_equal(before[today], after[today])
    assert not np.array_equal(before[~today], after[~today])


def test_prefight_probs_covers_every_fight_from_the_first_year():
    tables = make_tables()
    p = study.prefight_probs(tables, first_year=2008)
    year = tables["fights"]["date"].dt.year
    assert np.isnan(p[year < 2008]).all()
    assert ((p[year >= 2008] > 0) & (p[year >= 2008] < 1)).all()
