"""Synthetic feed boundaries and ESPN field names for the local fight screen."""

from email.utils import formatdate
from io import BytesIO
from types import SimpleNamespace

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
    with pytest.raises(ValueError, match="Wrong competitor"):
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
    f.tickers = {"a": "TICKER-A", "b": "TICKER-B"}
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


def test_settlement_pays_winner_100_and_loser_0(tmp_path):
    f = replay_with_market()
    from ufc_analyzer import paper

    f.ledger = paper.Ledger(tmp_path, "t")
    f.trade("buy", "a", 10, "likely", 361)
    f.payouts = {"TICKER-A": 1.0, "TICKER-B": 0.0}
    f.settle()
    last = f.ledger.trades[-1]
    assert (last["action"], last["price"], last["fee"]) == ("settle", 1.0, 0.0)
    assert "100¢ for TICKER-A" in last["reason"]["text"] and f.paper(399)["settled"]
    assert f.paper(399)["positions"] == [] and f.paper(399)["pnl"] > 0
    g = replay_with_market()
    g.ledger = paper.Ledger(tmp_path, "u")
    g.trade("buy", "a", 10, "likely", 361)
    g.payouts = {"TICKER-A": 0.0, "TICKER-B": 1.0}
    g.settle()
    assert g.ledger.trades[-1]["price"] == 0.0 and g.paper(399)["pnl"] < -2.4
    with pytest.raises(ValueError, match="over"):
        g.trade("buy", "a", 1, "likely", 400)


def test_no_settlement_without_a_known_result(tmp_path):
    from ufc_analyzer import paper

    f = replay_with_market()
    f.ledger = paper.Ledger(tmp_path, "t")
    f.trade("buy", "a", 10, "likely", 361)
    f.settle()  # results unknown
    assert f.ledger.positions()
    f.payouts = {"TICKER-A": 0.0, "TICKER-B": 0.0}
    f.settle()
    assert not f.ledger.positions() and f.ledger.trades[-1]["price"] == 0


def test_tie_settles_at_the_scalar_price_kalshi_paid(tmp_path):
    from ufc_analyzer import paper

    f = replay_with_market()
    f.ledger = paper.Ledger(tmp_path, "t")
    f.trade("buy", "a", 10, "likely", 361)
    f.payouts = {"TICKER-A": 0.5, "TICKER-B": 0.5}
    f.settle()
    last = f.ledger.trades[-1]
    assert not f.ledger.positions() and last["price"] == 0.5 and "Kalshi paid" in last["reason"]["text"]


def test_rewind_starts_a_new_session_and_keeps_the_old_file(tmp_path):
    from ufc_analyzer import paper

    f = replay_with_market()
    f.ledger = paper.Ledger(tmp_path, "t")
    f.trade("buy", "a", 10, "likely", 365)
    f.trade("sell", "a", 10, "sell all", 370)
    f.trade("buy", "a", 10, "likely", 362)  # earlier fight time than the last row: a rewound timeline
    assert f.ledger.session == "t-r2" and len(f.ledger.trades) == 1
    assert len(paper.Ledger(tmp_path, "t").trades) == 2
    f.rewind()  # B on a ledger that already has rows
    assert f.ledger.session == "t-r3"
    f.rewind()  # nothing traded yet: no empty session
    assert f.ledger.session == "t-r3"


def test_delay_is_time_to_next_price_move_and_causal():
    f = replay_with_market()
    f.books["a"] = Book(
        [
            {"ts": ts, "bid": m - 0.01, "ask": m + 0.01, "size": 1, "status": "active"}
            for ts, m in [(0, 0.50), (60, 0.51), (120, 0.55)]
        ]
    )
    out = f.delays([10], 300)
    assert out["rows"][0]["delay"] == 110 and out["median"] == 110 and out["threshold"] == 0.02
    assert f.delays([10], 100)["rows"][0] == {"delay": None, "reason": "waiting for a price move"}
    assert f.delays([10, 30, 70], 300)["median"] == 90  # delays 110, 90, 50 -> median 90
    assert f.delays([], 300)["median"] is None


def test_method_prices_or_a_reason():
    f = replay_with_market()
    none = f.state(361)["method"]
    assert none["note"] == "no method market for this fight"
    assert none["a"]["ko"] == {"reason": "no method market for this fight"}
    f.methods = {
        ("a", "ko"): Book([]),
        ("b", "sub"): Book([{"ts": 360, "bid": 0.1, "ask": 0.12, "size": 5, "status": "active"}]),
    }
    m = f.state(361)["method"]
    assert m["a"]["ko"] == {"reason": "no prices stored"} and m["b"]["sub"] == {"bid": 0.1, "ask": 0.12}
    assert m["a"]["sub"]["reason"] == "no method market for this fight" and m["note"] == ""
    f.methods = {("a", "ko"): Book([])}
    assert "no prices were stored" in f.state(361)["method"]["note"]


def test_mark_label_is_saved_as_person_source(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(screen, "LABELS", tmp_path)
    row = screen.save_mark("f1", {"video": "a.mp4", "t": 12.5, "label": "finish", "o": 40})
    saved = json.loads((tmp_path / "ringside_marks.jsonl").read_text())
    assert saved["source"] == "person" and saved["label"] == "finish" and saved["id"] == row["id"]
    for bad, error in (
        ({"video": "../a.mp4", "t": 1, "label": "finish"}, "Use a video basename"),
        ({"video": "a.mp4", "t": 1, "label": "x"}, "Invalid mark"),
    ):
        with pytest.raises(ValueError, match=error):
            screen.save_mark("f1", bad)


def test_pose_uses_the_current_cache_and_says_when_missing(tmp_path, monkeypatch):
    import json

    from ufc_analyzer.vision import dataset, pipeline

    monkeypatch.chdir(tmp_path)
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr("ufc_analyzer.vision.pose.DEFAULT_MODEL", model)
    item = {
        "path": "v.mp4",
        "fight_id": "F",
        "sha256": "ab" * 32,
        "boxes": [[0, 0, 5, 5]] * 2,
        "live": [[1, 9]],
    }
    index = tmp_path / "idx.json"
    index.write_text(json.dumps([item]))
    monkeypatch.setattr(dataset, "INDEX", index)
    assert screen.pose_for("v.mp4") is None  # nothing built yet for this tracker version
    path, key, _ = pipeline._cache(item["sha256"], model, None, item["boxes"], live=[[1, 9]], boxes_at=4)
    row = np.zeros(2, pipeline.POSE_ROW)
    row["t"] = [2, 3]
    row["boxes"][0, 0] = [1, 1, 2, 2]
    row["confidence"][0, 0] = 0.9
    row["joints"][0, 0] = 5
    pipeline._save_cache(path, key, row, size=np.array([640, 360]))
    got = screen.pose_for("v.mp4")
    assert got["size"] == [640, 360] and [r["t"] for r in got["rows"]] == [2, 3]
    assert got["rows"][0]["bodies"][0] is not None and got["rows"][0]["bodies"][1] is None
    monkeypatch.setattr(pipeline, "TRACKER_VERSION", pipeline.TRACKER_VERSION + 1)
    assert screen.pose_for("v.mp4") is None  # a bump hides the old file


def test_bug_refuses_times_past_any_video(monkeypatch, tmp_path):
    import json

    from scripts import ufc_ringside
    from ufc_analyzer.vision import dataset

    index = tmp_path / "index.json"
    index.write_text(json.dumps([{"path": "clip.mp4", "names": ["A", "B"]}]))
    monkeypatch.setattr(dataset, "INDEX", index)
    assert ufc_ringside.bug_for("clip.mp4", 1e308) == {"read": False, "why": "time outside the video"}


def test_state_get_is_read_only_and_post_settles(tmp_path):
    from types import SimpleNamespace

    from ufc_analyzer import paper

    f = replay_with_market()
    f.ledger = paper.Ledger(tmp_path, "t")
    f.trade("buy", "a", 1, "likely", 361)
    f.payouts = {"TICKER-A": 1.0, "TICKER-B": 0.0}
    handler = screen.Handler.__new__(screen.Handler)
    handler.server = SimpleNamespace(host="localhost:8765", fight=f)
    handler.path = "/state?400"
    handler.headers = {"Host": handler.server.host}
    responses = []
    handler.send = handler.send_error = responses.append
    handler.do_GET()
    assert responses[-1]["paper"]["positions"]
    assert len(f.ledger.trades) == 1
    handler.do_POST()
    assert responses[-1] == 403
    assert len(f.ledger.trades) == 1
    handler.headers["Origin"] = "http://" + handler.server.host
    handler.path = "/state?399"
    handler.do_POST()
    assert len(f.ledger.trades) == 1
    handler.path = "/state?400"
    handler.do_POST()
    handler.do_POST()
    assert responses[-1]["paper"]["settled"]
    assert len(f.ledger.trades) == 2


def test_ringside_mark_survives_torn_tail(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(screen, "LABELS", tmp_path)
    path = tmp_path / "ringside_marks.jsonl"
    path.write_bytes(b"{")
    row = screen.save_mark("f1", {"video": "a.mp4", "t": 12.5, "label": "finish"})
    assert json.loads(path.read_bytes().splitlines()[-1]) == row


@pytest.mark.parametrize(
    "action,side,qty,source,error",
    [
        ("buy", "b", 1, "likely", "quote"),
        ("buy", "a", 0, "likely", "Quantity"),
        ("sell", "a", 1, "sell", "Not enough"),
    ],
)
def test_invalid_earlier_trade_keeps_ledger(tmp_path, action, side, qty, source, error):
    from ufc_analyzer import paper

    f = replay_with_market()
    ledger = f.ledger = paper.Ledger(tmp_path, "t")
    f.trade("buy", "a", 1, "likely", 365)
    with pytest.raises(ValueError, match=error):
        f.trade(action, side, qty, source, 362)
    assert f.ledger is ledger
    assert len(ledger.trades) == 1


def test_outcome_names_winner_and_method_only_from_stored_results():
    f = fight()
    assert f.outcome() is None
    f.results = {"a": "no", "b": "yes"}
    assert f.outcome() == {"winner": "b", "method": None}
    f.methods = {("b", "sub"): SimpleNamespace(result="no"), ("a", "ko"): SimpleNamespace(result="no")}
    assert f.outcome() == {"winner": "b", "method": None}  # the winner's KO market is missing: no guess
    f.methods[("b", "ko")] = SimpleNamespace(result="no")
    assert f.outcome() == {"winner": "b", "method": "decision"}
    f.methods[("b", "sub")].result = "yes"
    assert f.outcome() == {"winner": "b", "method": "sub"}
