import csv
import json
import sqlite3
from contextlib import closing

import pytest

from ufc_analyzer import inplay_data as data
from ufc_analyzer import inplay_markets as markets

DAY = "2026-02-01"
EVENT = "KXUFCFIGHT-26FEB01TEST"
TICKER = EVENT + "-ALPHA"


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
        for name in ("Alpha", "Bravo"):
            ticker = f"{EVENT}-{name.upper()}"
            metadata = {
                "ticker": ticker,
                "event_ticker": EVENT,
                "yes_sub_title": name,
                "rules_primary": f"If {name} wins the Alpha vs Bravo professional MMA fight originally "
                "scheduled for Feb 1, 2026, then the market resolves to Yes.",
            }
            connection.execute("insert into markets values(?,?,?)", (ticker, 1, json.dumps(metadata)))
        connection.executemany(
            "insert into bars values(?,?,?,?,?)",
            [
                (TICKER, 420, 0.54, 0.58, 3),
                (EVENT + "-BRAVO", 410, 0.22, 0.26, 2),
                (TICKER, 410, 0.46, 0.50, 2),
            ],
        )
        yield connection


@pytest.fixture
def mapping():
    return {
        "date": DAY,
        "a": "Alpha",
        "b": "Bravo",
        "event_ticker": EVENT,
        "ticker": TICKER,
        "target": "a",
        "espn_id": "espn-1",
    }


def test_binding_verifies_yes_side_and_matches_reversed_fighters(archive, mapping):
    series, metadata, key, starts, end = markets.binding(archive, mapping)
    assert (series, metadata["ticker"], key, starts, end) == (
        "KXUFCFIGHT",
        TICKER,
        "espn-1",
        {1: 50, 2: 410},
        600,
    )
    with pytest.raises(ValueError, match=f"unverified YES side or wording {TICKER}"):
        markets.binding(archive, dict(mapping, target="b"))


@pytest.mark.parametrize("duplicate", [False, True], ids=["missing", "duplicate"])
def test_binding_requires_unique_fight(archive, mapping, duplicate):
    if duplicate:
        archive.execute("insert into fights select 'espn-2',day,a,b,plays from fights")
    else:
        archive.execute("delete from fights")
    with pytest.raises(ValueError, match=f"no unique match for {DAY} Alpha Bravo"):
        markets.binding(archive, mapping)


def test_binding_rejects_unknown_ticker(archive, mapping):
    ticker = EVENT + "-UNKNOWN"
    with pytest.raises(ValueError, match=f"unknown contract {ticker}"):
        markets.binding(archive, dict(mapping, ticker=ticker))


def test_read_books_returns_only_requested_ticker_in_timestamp_order(archive):
    assert markets.read_books(archive, TICKER) == [
        {"ts": 410, "bid": 0.46, "ask": 0.50, "size": 2, "status": "active"},
        {"ts": 420, "bid": 0.54, "ask": 0.58, "size": 3, "status": "active"},
    ]


def write_mappings(tmp_path, *rows):
    with (tmp_path / "contracts.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_replay_rejects_duplicate_ticker_mapping(archive, mapping, tmp_path):
    write_mappings(tmp_path, mapping, mapping)
    with pytest.raises(ValueError, match=f"repeated mapping {TICKER}"):
        markets.replay()


@pytest.mark.parametrize("excluded_result", [None, "", "void", "scalar", 0.5])
@pytest.mark.parametrize(("settled_result", "net"), [("yes", 0.47), ("no", -0.53)])
def test_replay_scores_only_binary_settlements(
    archive, mapping, tmp_path, excluded_result, settled_result, net
):
    other = EVENT + "-BRAVO"
    write_mappings(tmp_path, mapping, dict(mapping, ticker=other, target="b"))
    for ticker, result in ((TICKER, settled_result), (other, excluded_result)):
        if result is not None:
            archive.execute(
                "update markets set metadata=json_set(metadata, '$.result', ?) where ticker=?",
                (result, ticker),
            )
    (tmp_path / "rounds.json").write_text(
        json.dumps([{"date": DAY, "a": "Alpha", "b": "Bravo", "n": 1, "prob": {"a": 0.65, "b": 0.35}}])
    )

    result = markets.replay()["KXUFCFIGHT"][0]

    assert result["signals"] == result["count"] == 1
    assert result["net"] == pytest.approx(net)
    assert result["trades"][0]["ticker"] == TICKER
    coverage = json.loads((tmp_path / "coverage.json").read_text())
    assert coverage[0]["predictions"] == 1
    assert coverage[1] == {
        "ticker": other,
        "fight": "espn-1",
        "quotes": 1,
        "predictions": 0,
        "excluded": "unsettled or void",
    }
