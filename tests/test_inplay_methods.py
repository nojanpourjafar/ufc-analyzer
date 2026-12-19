"""Offline method-price backfill tests."""

import json
import sqlite3
from datetime import date
from urllib.error import HTTPError

import pytest

from ufc_analyzer import inplay_data as data
from ufc_analyzer import inplay_markets as markets


@pytest.fixture
def archive(monkeypatch):
    connection = sqlite3.connect(":memory:")
    monkeypatch.setattr(data.sqlite3, "connect", lambda *args, **kwargs: connection)
    connection = data.db()
    monkeypatch.setattr(markets, "db", lambda: connection)
    plays = [
        {"wallclock": 530, "type": {"text": "Fight Over"}},
        {"wallclock": 50, "type": {"text": "Round Start"}, "period": {"number": 1}},
    ]
    for day, suffix, when in [
        ("2026-03-02", "26MAR01TEST", "Mar 1, 2026"),
        ("2026-02-01", "26FEB01TEST", "Feb 1, 2026"),
    ]:
        connection.execute(
            "insert into fights values(?,?,?,?,?)", (day, day, "Bravo", "Alpha", json.dumps(plays))
        )
        event = f"KXUFCFIGHT-{suffix}"
        for name in ("Alpha", "Bravo"):
            ticker = f"{event}-{name.upper()}"
            market = {
                "ticker": ticker,
                "event_ticker": event,
                "yes_sub_title": name,
                "rules_primary": f"If {name} wins the Alpha vs Bravo professional MMA fight originally "
                f"scheduled for {when}, then the market resolves to Yes.",
            }
            connection.execute("insert into markets values(?,?,?)", (ticker, 1, json.dumps(market)))
        for outcome in ("A-KO", "A-SUB", "B-KO"):
            connection.execute("insert into markets values(?,?,?)", (f"KXUFCMOV-{suffix}-{outcome}", 1, "{}"))
    connection.execute("insert into bars values(?,?,?,?,?)", ("KXUFCMOV-26MAR01TEST-A-SUB", 120, 0.4, 0.5, 1))
    yield connection


@pytest.mark.parametrize("fail", [False, True])
def test_methods_collects_only_missing_bars(archive, monkeypatch, capsys, fail):
    calls = []

    def collect(c, ticker, start, end):
        calls.append((ticker, start, end))
        if fail and ticker.endswith("B-KO"):
            raise HTTPError("https://example.test", 429, "rate limited", None, None)
        c.execute("insert into bars values(?,?,?,?,?)", (ticker, 120, 0.4, 0.5, 1))

    monkeypatch.setattr(markets, "collect", collect)
    assert markets.methods(date(2026, 3, 1) if fail else None, None if fail else 1) == int(fail)
    assert calls == [
        ("KXUFCMOV-26MAR01TEST-A-KO", 50, 530),
        ("KXUFCMOV-26MAR01TEST-B-KO", 50, 530),
    ]
    output = capsys.readouterr().out
    assert f"1 fights, 3 markets, {1 if fail else 2} bars added, 1 skipped" in output
    if fail:
        assert "Stopped at KXUFCMOV-26MAR01TEST-B-KO with HTTP 429" in output
