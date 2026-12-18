"""Synthetic feed boundaries and ESPN field names for the local fight screen."""

from email.utils import formatdate
from io import BytesIO

import numpy as np
import pytest

from scripts import ufc_ringside as screen
from ufc_analyzer.inplay_replay import Book


def fight():
    prior = np.array([1500, 0.5, 0.1, 0.1, 0.2, 0.2])
    f = screen.Fight("test", "2026-01-24", ["A", "B"], 3, (prior, prior))
    f.plays = [(0, "round start", 1), (300, "round end", 1), (360, "round start", 2), (400, "fight over", 0)]
    f.rounds[1] = (360, np.array([[0, 27, 45, 0, 0, 0, 61], [0, 37, 65, 0, 1, 0, 0]]))
    f.receipts = dict.fromkeys(["ESPN", "Stats A", "Stats B", "Kalshi"], 360)
    f.quotes = {"a": {"status": "active", "ts": 361, "ask": 0.25, "bid": 0.24, "size": 1}}
    return f


def test_replay_prefix():
    f = fight()
    f.start = 0
    f.books = {"a": Book([f.quotes["a"]])}
    first = f.state(299)
    assert first["p"] == {"a": 0.5, "b": 0.5}
    assert not first["stats"] and not first["likely"]
    assert f.state(360)["stats"][0][1] == 27
    assert not f.state(360)["likely"]
    assert f.state(361)["likely"]
    assert not f.state(400)["likely"]
    f.rounds.clear()
    f.books.clear()
    f.plays = f.plays[:1]
    assert first == f.state(299)


def test_stale_or_suspended_abstains():
    f = fight()
    assert f.state(365)["likely"]
    assert not f.state(365.04)["likely"]
    f.quotes["a"]["status"] = "suspended"
    assert not f.state(363)["likely"]
    f.quotes["a"]["status"] = "active"
    f.rounds[1][1][:] = 0
    assert not f.state(363)["likely"]
    f.errors["Kalshi"] = "timeout"
    assert f.state(363)["risk"]["submission60"] > 0


def test_rank_separates_value():
    q = {"ts": 1, "status": "active", "size": 1, "bid": 0.1, "ask": 0.2}
    likely, value = screen.rank({"a": 0.7, "b": 0.3}, {"a": {**q, "ask": 0.8}, "b": q}, 2)
    assert likely[0]["side"] == "a" and likely[0]["edge"] < 0
    assert value[0]["side"] == "b" and value[0]["fee"] == 0.02 and value[0]["edge"] == 0.07


def test_cache_age(monkeypatch):
    stub = BytesIO(b"{}")
    stub.headers = {"Age": "6", "Date": formatdate(1000, usegmt=True)}
    monkeypatch.setattr(screen, "urlopen", lambda *_a, **_kw: stub)
    monkeypatch.setattr(screen.time, "time", lambda: 1000)
    assert screen.get("https://example.invalid", timed=True) == ({}, 994)


def test_espn_stats_mapping():
    body = {
        "$ref": "https://sports.core.api.espn.com/competitors/3022345/statistics/0",
        "splits": {
            "categories": [
                {
                    "stats": [
                        {"name": k, "value": v}
                        for k, v in [
                            ("timeInControl", 355),
                            ("knockDowns", 2),
                            ("sigStrikesAttempted", 254),
                            ("sigStrikesLanded", 144),
                            ("takedownsAttempted", 3),
                            ("takedownsLanded", 3),
                            ("submissions", 0),
                        ]
                    ]
                }
            ]
        },
    }
    assert screen.stats(body, "3022345").tolist() == [2, 144, 254, 3, 3, 0, 355]
    with pytest.raises(ValueError):
        screen.stats(body, "4008549")


def test_auto_selects_only_one_in_progress_bout(monkeypatch):
    bout = {"id": "2", "status": {"type": {"state": "in"}}}
    card = {"id": "1", "date": "2026-05-09T21:00Z", "competitions": [bout]}
    future = {**card, "date": "2027-01-16T22:00Z"}
    monkeypatch.setattr(screen, "get", lambda url: {"events": [card, future]})
    assert screen.active_bout() == "1/2"
    card["competitions"].append({**bout, "id": "3"})
    with pytest.raises(ValueError, match="unique"):
        screen.active_bout()
    bout["status"]["type"]["state"] = "post"
    with pytest.raises(ValueError, match="locked"):
        screen.active_bout()


def replay_with_market():
    f = fight()
    f.start, f.end = 0, 400
    f.books = {"a": Book([f.quotes["a"]])}
    return f


def test_missing_inputs_do_not_crash_the_screen_state():
    import json

    f = replay_with_market()
    full = f.state(361)
    assert full["market"]["a"]["bid"] == 0.24 and "b" not in full["market"]
    f.books.clear()
    f.rounds.clear()
    bare = f.state(361)
    assert bare["market"] == {} and bare["stats"] is None and not bare["likely"]
    assert bare["vision"]["available"] and bare["vision"]["trained"] is False
    json.dumps(bare, allow_nan=False)
    line = f.timeline(step=100)
    assert line["points"][-1]["mid"] is None and line["points"][0]["o"] == 0
    assert {e["k"] for e in line["events"]} >= {"round start", "round end"}


def test_buy_ask_clears_threshold():
    assert screen.buy_ask(0.5) == 42 and screen.buy_ask(0.04) is None


def test_ringside_files_are_served():
    assert (screen.UI / "ringside.css").is_file() and "/ringside.css" in (
        screen.UI / "ringside.html"
    ).read_text()
    assert "/style.css" not in (screen.UI / "ringside.html").read_text()


def test_trade_reason_comes_from_server_inputs(tmp_path):
    from ufc_analyzer import paper

    f = replay_with_market()
    f.ledger = paper.Ledger(tmp_path, "t")
    with pytest.raises(ValueError, match="quote"):
        f.trade("buy", "b", 10, "likely", 361)  # no quote on that side
    row = f.trade("buy", "a", 10, "likely", 361)
    assert row["price"] == 0.25 and row["reason"]["list"] == "likely" and "ask 25¢" in row["reason"]["text"]
    assert row["reason"]["edge"] == pytest.approx(
        row["reason"]["model_p"] - 0.25 - paper.fee(1, 0.25), abs=1e-6
    )
    sold = f.trade("sell", "a", 10, "sell all", 361)
    assert sold["price"] == 0.24 and f.paper(361)["positions"] == []
    assert f.paper(361)["pnl"] == pytest.approx(-0.1 - row["fee"] - sold["fee"])
