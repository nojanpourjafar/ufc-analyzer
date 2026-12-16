"""Historical overlay invariants without any downloads."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import ufc_context as ctx


def card(day, a, b, winner=1, method=0):
    f = SimpleNamespace(
        date=pd.Timestamp(day), event="Card", fighter_a=a, fighter_b=b, result=winner, minutes=2.1, round=1
    )
    return f, 3, method, np.array([1530, 0.6, 0.3, 0.1, 0.2, 0.1]), np.array([1490, 0.5, 0.2, 0.2, 0.2, 0.2])


@pytest.fixture
def fights(monkeypatch):
    rows = [
        card("2025-01-01", "José", "Prior"),
        card("2026-01-01", "José", "Same day"),
        card("2026-01-01", "José", "Zed"),
        card("2026-02-01", "José", "Later"),
    ]
    monkeypatch.setattr(ctx, "history", lambda: iter(rows))
    return rows


def test_context_excludes_outcome_duration_and_same_day_trends(fights):
    data = ctx.context("2026-01-01", "Jose", "Zed")
    assert data["a"] == "José"
    assert data["cutoff"] == data["clock_training_before"] == "2026-01-01"
    assert data["trends_a"]["eligible_fights"] == 1
    assert data["trends_a"]["last_five"] == "W"
    assert data["trends_b"]["last_fight"] is None
    assert [row["seconds"] for row in data["clock"]] == list(range(0, 900, 15))
    assert all(0 <= row[k] <= 1 for k in ctx.risk.TARGETS for row in data["clock"])
    for f, *_ in fights[1:]:
        f.result = 0
        f.minutes = 15.0
        f.round = 3
    fights[2] = (*fights[2][:2], 2, *fights[2][3:])
    assert ctx.context("2026-01-01", "Jose", "Zed") == data


def test_corner_order_and_unique_matching(fights):
    a = ctx.context("2026-01-01", "Jose", "Zed")
    b = ctx.context("2026-01-01", "Zed", "JOSE")
    assert a["elo_win_a"] == pytest.approx(b["elo_win_b"])
    assert a["prior_a"] == b["prior_b"]
    assert a["clock"] == b["clock"]
    with pytest.raises(ValueError, match="reserved"):
        ctx.context("2027-01-01", "Jose", "Zed")
    with pytest.raises(ValueError, match="distinct"):
        ctx.context("2026-01-01", "Jose", "José")
    fights.insert(2, fights[2])
    with pytest.raises(ValueError, match="one eligible"):
        ctx.context("2026-01-01", "Jose", "Zed")


def test_refit_never_uses_later_rows(monkeypatch):
    ids = [("2024-01-01", str(i), None) for i in range(60)] + [("2025-01-01", "future", None)]
    labels = np.repeat((np.arange(61) % 2 == 0)[:, None], len(ctx.risk.TARGETS), axis=1)
    design = np.ones((61, 9))
    monkeypatch.setattr(ctx.risk, "_sample", lambda c: (ids, design, labels, {}))
    before = ctx.clock_weights(2025)
    assert before["cutoff"] == "2025"
    labels[-1] = False
    design[-1] = 100
    assert ctx.clock_weights(2025) == before
    with pytest.raises(ValueError, match="Too few"):
        ctx.clock_weights(2024)
