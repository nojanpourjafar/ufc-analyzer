import io
import json

import numpy as np
import pytest

from ufc_analyzer import espn, evaluate


def test_get_json_sends_user_agent_and_parses(monkeypatch):
    seen = {}

    def fake(req, timeout):
        seen["ua"], seen["timeout"] = req.get_header("User-agent"), timeout
        return io.BytesIO(b'{"ok": 1}')

    monkeypatch.setattr(espn.urllib.request, "urlopen", fake)
    assert espn.get_json("http://x", timeout=5) == {"ok": 1}
    assert seen == {"ua": "ufc-analyzer", "timeout": 5}


def test_get_json_rejects_non_json(monkeypatch):
    monkeypatch.setattr(espn.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"<html>"))
    with pytest.raises(json.JSONDecodeError, match="Expecting value"):
        espn.get_json("http://x")


def test_parse_card_empty_and_malformed():
    assert espn.parse_card({}).empty
    assert list(espn.parse_card({}).columns) == espn.CARD_COLUMNS
    # a bout without exactly two fighters is skipped, not guessed at
    event = {"id": 1, "date": "2026-01-01T00:00Z", "competitions": [{"id": 9, "competitors": [{"id": 1}]}]}
    assert espn.parse_card({"events": [event]}).empty


def test_parse_card_orders_fighters_and_falls_back_to_event_date():
    comp = {
        "id": 5,
        "competitors": [
            {"id": 2, "order": 2, "athlete": {"displayName": "B"}},
            {"id": 1, "order": 1, "athlete": {"displayName": "A"}},
        ],
    }
    card = espn.parse_card({"events": [{"id": 7, "date": "2026-01-01T00:00Z", "competitions": [comp]}]})
    row = card.iloc[0]
    assert (row.fighter_1, row.fighter_2, row.id_1, row.event_id) == ("A", "B", "1", "7")
    assert str(row.start.date()) == "2026-01-01" and row.state == "" and row.weight_class == ""


def test_parse_moneylines_needs_both_sides_and_skips_junk():
    one = {"items": [{"homeAthleteOdds": {"athlete": {"$ref": "x/athletes/1?lang=en"}, "moneyLine": -150}}]}
    assert espn.parse_moneylines(one) == {}
    assert espn.parse_moneylines({}) == {}
    both = {
        "items": [
            {"homeAthleteOdds": None, "awayAthleteOdds": {}},
            {
                "homeAthleteOdds": {"athlete": {"$ref": "x/athletes/1?lang=en"}, "moneyLine": -150},
                "awayAthleteOdds": {"athlete": {"$ref": "x/athletes/2"}, "moneyLine": 130},
            },
        ]
    }
    assert espn.parse_moneylines(both) == {"1": -150.0, "2": 130.0}


def test_fetch_card_tolerates_missing_odds(monkeypatch):
    comp = {
        "id": 5,
        "competitors": [
            {"id": 1, "order": 1, "athlete": {"displayName": "A"}},
            {"id": 2, "order": 2, "athlete": {"displayName": "B"}},
        ],
    }
    board = {"events": [{"id": 7, "date": "2026-01-01T00:00Z", "competitions": [comp]}]}

    def fake(url, timeout=30):
        if "odds" in url:
            raise OSError("down")
        return board

    monkeypatch.setattr(espn, "get_json", fake)
    card = espn.fetch_card()
    assert len(card) == 1 and np.isnan(card.ml_1[0]) and np.isnan(card.ml_2[0])


def test_calibration_and_scores_on_edges():
    p, y = np.array([0.0, 1.0, 0.5]), np.array([0, 1, 1])
    table = evaluate.calibration_table(p, y, bins=2)
    assert table.fights.sum() == 3 and set(table.index) <= {"0.0-0.5", "0.5-1.0"}
    assert np.isfinite(evaluate.log_loss(np.array([0.0, 1.0]), np.array([1, 0])))  # clipped, not inf
    out = evaluate.summarize(np.array([0.9, 0.1]), np.array([1, 0]))
    assert out["elo"]["accuracy"] == 1.0 and out["coin_flip"]["brier"] == 0.25
    assert evaluate.accuracy(np.array([0.5]), np.array([1])) == 1.0
