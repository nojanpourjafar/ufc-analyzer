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
