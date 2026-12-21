"""Edge cases around money and replay clocks that earlier tests let slip: each fails if one small rule is broken."""

import csv
import json
import os
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from ufc_analyzer import inplay_data as data
from ufc_analyzer import inplay_markets as markets
from ufc_analyzer import inplay_replay as replay
from ufc_analyzer import inplay_risk as risk
from ufc_analyzer import paper
from ufc_analyzer.ringside_fight import Fight, rank

R = {"text": "t", "list": "value"}


def test_fee_rejects_zero_size_and_zero_price():
    with pytest.raises(ValueError, match="invalid contract price or size"):
        paper.fee(0, 0.5)
    with pytest.raises(ValueError, match="invalid contract price or size"):
        paper.fee(1, 0.0)
    with pytest.raises(ValueError, match="invalid contract price or size"):
        replay.fee(0.0)


def test_quantity_limit_is_inclusive_at_1000(tmp_path):
    led = paper.Ledger(tmp_path, "cap")
    led.trade("buy", "a", 1000, 0.5, R, "c", 0.0, ticker="A")
    with pytest.raises(ValueError, match="1 to 1000"):
        led.trade("buy", "a", 1001, 0.5, R, "c", 1.0, ticker="A")


def test_summary_does_not_mark_a_position_against_another_contracts_bid(tmp_path):
    led = paper.Ledger(tmp_path, "tk")
    led.trade("buy", "a", 2, 0.4, R, "c", 0.0, ticker="OLD")
    row = led.summary({"a": 0.9}, tickers={"a": "NEW"})["positions"][0]
    assert row["bid"] is None and row["open"] == 0.0


def test_session_with_one_contract_still_open_is_not_settled(tmp_path):
    led = paper.Ledger(tmp_path, "half")
    led.trade("buy", "a", 1, 0.4, R, "c", 0.0, ticker="X")
    led.trade("buy", "b", 1, 0.4, R, "c", 1.0, ticker="Y")
    led.settle("R1", 2.0, payouts={"X": 1.0})
    s = led.summary({})
    assert [p["side"] for p in s["positions"]] == ["b"] and s["settled"] is False
    led.settle("R1", 3.0, payouts={"Y": 0.0})
    assert led.summary({})["settled"] is True


def test_every_ledger_row_is_fsynced(tmp_path, monkeypatch):
    synced = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    led = paper.Ledger(tmp_path, "dur")
    led.trade("buy", "a", 1, 0.4, R, "c", 0.0, ticker="X")
    assert len(synced) == 1
    led.settle("R1", 1.0, payouts={"X": 1.0})
    assert len(synced) == 2


def _signal(**kw):
    return {"ts": 100, "stop": 110, "ticker": "T", "fight": "f", "p": 0.9, "y": 1, "day": "d", **kw}


BOOK = {"T": [{"ts": 100, "bid": 0.4, "ask": 0.42, "size": 5, "status": "active"}]}


def test_forecast_arriving_exactly_at_the_stop_is_never_scored():
    out = replay.run([_signal()], BOOK, 10, ttl=59)
    assert (out["count"], out["rejections"], out["eligible"]) == (0, 0, 0)


def test_fill_cannot_happen_at_or_after_the_stop_even_if_the_decision_was_earlier():
    out = replay.run([_signal(stop=105)], BOOK, 10, order=10, ttl=59)
    assert (out["count"], out["rejections"]) == (0, 1)


def _quote(**kw):
    return {"ts": 100.0, "bid": 0.4, "ask": 0.42, "size": 5, "status": "active", **kw}


def test_rank_drops_a_quote_at_its_close_time():
    probs = {"a": 0.9}
    assert rank(probs, {"a": _quote(close=105.0)}, 104.0)[0]
    assert rank(probs, {"a": _quote(close=105.0)}, 105.0) == ([], [])


def test_live_quotes_go_stale_after_five_seconds_but_replay_allows_a_minute():
    probs = {"a": 0.9}
    assert rank(probs, {"a": _quote()}, 106.0) == ([], [])
    assert rank(probs, {"a": _quote()}, 106.0, replay=True)[0]


def test_value_list_needs_five_points_of_net_edge():
    # ask .42 -> limit .43, fee .02: p .46 leaves .01 net, p .52 leaves .07
    likely, value = rank({"a": 0.46, "b": 0.52}, {"a": _quote(), "b": _quote()}, 101.0)
    assert [r["side"] for r in likely] == ["b", "a"]
    assert [r["side"] for r in value] == ["b"]


def test_replay_clock_never_runs_past_the_end_of_the_fight():
    fight = Fight.__new__(Fight)
    fight.start, fight.end = 1000.0, 1600.0
    assert fight.at(10_000) == 1600.0 and fight.at(30) == 1030.0


def test_risk_fits_only_on_fights_before_the_cutoff(monkeypatch):
    ids = [(f"2025-01-{i % 28 + 1:02d}", f"f{i}", float(j)) for i in range(70) for j in (0, 1)]
    ids += [("2026-02-01", f"g{i}", 0.0) for i in range(3)]
    flag = np.array([i % 2 for i in range(70) for _ in (0, 1)] + [0, 1, 0], dtype=float)
    x = np.ones((len(ids), 3))
    seen = []
    monkeypatch.setattr(risk, "_sample", lambda c: (ids, x, np.tile(flag[:, None], (1, 5)), {}))
    monkeypatch.setattr(risk, "save", lambda *a: None)
    monkeypatch.setattr(risk, "beta", lambda xs, ys, l2: (seen.append((len(xs), len(ys))), np.zeros(3))[1])
    risk.risk()
    assert seen and set(seen) == {(140, 140)}


DAY = "2026-02-03"
EVENT = "KXUFCMOV-26FEB01TEST"


@pytest.fixture
def archive(monkeypatch, tmp_path):
    with closing(sqlite3.connect(":memory:")) as connection:
        monkeypatch.setattr(data.sqlite3, "connect", lambda *args, **kwargs: connection)
        monkeypatch.setattr(data, "ROOT", tmp_path)
        monkeypatch.setattr(markets, "ROOT", tmp_path)
        monkeypatch.setattr(markets, "db", lambda: connection)
        data.db()
        plays = [
            {"wallclock": 50, "type": {"text": "Round Start"}, "period": {"number": 1}},
            {"wallclock": 410, "type": {"text": "Round Start"}, "period": {"number": 2}},
            {"wallclock": 600, "type": {"text": "Fight Over"}},
        ]
        connection.execute(
            "insert into fights values(?,?,?,?,?)", ("espn-1", DAY, "Bravo", "Alpha", json.dumps(plays))
        )
        yield connection


def _contract(connection, event, ticker):
    meta = {"ticker": ticker, "event_ticker": event, "result": "yes"}
    connection.execute("insert into markets values(?,?,?)", (ticker, 1, json.dumps(meta)))
    return {
        "date": DAY,
        "a": "Alpha",
        "b": "Bravo",
        "event_ticker": event,
        "ticker": ticker,
        "target": "a_sub",
        "espn_id": "espn-1",
    }


def test_contract_two_days_from_the_fight_is_refused(archive):
    row = _contract(archive, EVENT, EVENT + "-A")
    with pytest.raises(ValueError, match="wrong contract date"):
        markets.binding(archive, row)
    near = _contract(archive, "KXUFCMOV-26FEB02TEST", "KXUFCMOV-26FEB02TEST-A")
    assert markets.binding(archive, near)[2] == "espn-1"


def test_receipt_time_can_delay_a_forecast_but_never_pull_it_before_the_round(archive, tmp_path):
    row = dict(
        _contract(archive, "KXUFCMOV-26FEB03TEST", "KXUFCMOV-26FEB03TEST-A"),
        available_1="1970-01-01T00:01:00Z",
    )
    archive.execute(
        "insert into bars values(?,?,?,?,?)",
        ("KXUFCMOV-26FEB03TEST-A", 60, 0.40, 0.42, 5),
    )
    archive.execute(
        "insert into bars values(?,?,?,?,?)",
        ("KXUFCMOV-26FEB03TEST-A", 410, 0.40, 0.42, 5),
    )
    with (tmp_path / "contracts.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    (tmp_path / "rounds.json").write_text(
        json.dumps([{"date": DAY, "a": "Alpha", "b": "Bravo", "n": 1, "prob": {"a_sub": 0.9}}])
    )
    trade = markets.replay(strict=True)["KXUFCMOV_sub"][0]["trades"]
    assert [t["ts"] for t in trade] == [410]
