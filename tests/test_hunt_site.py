import json

import numpy as np
import pandas as pd

from ufc_analyzer import site

NOW = pd.Timestamp("2026-12-31", tz="UTC")


def _log(**over):
    row = {
        "fight_id": "1", "event": "E", "start": pd.Timestamp("2027-01-01", tz="UTC"),
        "weight_class": "Lightweight", "bout_order": 1, "fighter_1": "A", "fighter_2": "B", "p_1": 0.6,
        "p_elo_1": 0.5, "p_market_1": np.nan, "predicted_at": "2026-12-30T00:00:00Z", "status": "pending",
    }  # fmt: skip
    return pd.DataFrame([row | over])


def test_feed_is_strict_json_when_weight_class_is_missing():
    feed = site.next_json(_log(weight_class=np.nan), NOW)
    json.loads(feed, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_missing_weight_class_is_not_printed_as_nan():
    card = site.current_card(_log(weight_class=np.nan), NOW)
    assert "nan" not in site.main_event(card.iloc[0]).lower()


def test_card_keeps_every_fight_when_the_event_is_renamed_between_runs():
    start = pd.Timestamp("2027-01-01 02:00", tz="UTC")
    old = _log(
        fight_id="1", event="UFC Fight Night: Old", start=start, bout_order=2, fighter_1="A", fighter_2="B"
    )
    new = _log(fight_id="2", event="UFC 400: New", start=start, bout_order=1, fighter_1="C", fighter_2="D")
    roster = pd.concat([old, new]).assign(event="UFC 400: New")
    card = site.current_card(pd.concat([old, new]), NOW, roster)
    assert sorted(card["fight_id"]) == ["1", "2"]
    assert set(card["event"]) == {"UFC 400: New"}


def test_feed_times_are_utc_whatever_zone_they_arrive_in():
    from ufc_analyzer.site import _utc_z

    assert _utc_z(pd.Timestamp("2027-01-01 18:00", tz="America/New_York")) == "2027-01-01T23:00:00Z"
    assert _utc_z(pd.Timestamp("2027-01-01 23:00")) == "2027-01-01T23:00:00Z"
