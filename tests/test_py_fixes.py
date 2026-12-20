"""Regression checks for the logging, fetch-order, odds-provider, cache and book-parsing fixes."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer import data, espn, inplay_data, live
from ufc_analyzer.vision import fight_state as fs
from ufc_analyzer.vision.types import Danger, Frame, Perception


def pick(a, b, p, fight_id="1"):
    row = {c: "" for c in live.LOG_COLUMNS} | {
        "fight_id": fight_id, "event": "E", "start": "2026-01-01T02:00:00Z", "fighter_1": a,
        "fighter_2": b, "p_1": p, "p_elo_1": p, "bout_order": 1, "known_1": True, "known_2": True,
        "predicted_at": "2025-12-30T00:00:00Z",
    }  # fmt: skip
    return pd.DataFrame([row], columns=live.LOG_COLUMNS)


def test_py1_flipped_fighter_order_is_one_fight(tmp_path):
    path = tmp_path / "picks.csv"
    live.append_picks(path, pick("Ann Lee", "Bo Cruz", 0.7))
    log, added = live.append_picks(path, pick("Bo Cruz", "Ann Lee", 0.4))
    assert added == 0 and len(path.read_text().splitlines()) == 2 and log["p_1"].tolist() == [0.7]


def test_py1_old_file_with_a_flipped_duplicate_reads_as_one_and_is_not_rewritten(tmp_path):
    path = tmp_path / "picks.csv"
    both = pd.concat([pick("Ann Lee", "Bo Cruz", 0.7), pick("Bo Cruz", "Ann Lee", 0.4)])
    both.to_csv(path, index=False)
    before = path.read_bytes()
    log = live.read_log(path)
    assert log["p_1"].tolist() == [0.7]
    graded = live.grade(
        log,
        pd.DataFrame(
            {"fighter_a": ["X"], "fighter_b": ["Y"], "date": pd.to_datetime(["2020-01-01"]), "result": [1.0]}
        ),
        pd.Timestamp("2026-01-01", tz="UTC"),
    )
    assert len(graded) == 1 and path.read_bytes() == before


def test_py2_zero_byte_log_is_treated_as_missing(tmp_path):
    path = tmp_path / "picks.csv"
    path.touch()
    assert live.read_log(path).empty
    log, added = live.append_picks(path, pick("A", "B", 0.6))
    assert added == 1 and len(log) == 1 and path.read_text().startswith("fight_id,")


def _state(m, rnd, clock):
    return m.update(
        Frame(0.0, np.zeros((1, 1, 3)), rnd, clock),
        Perception(0.0, "unknown", 0.0, None, ({}, {})),
        Danger(0.0, 60.0, None, None, None),
    )


def test_py3_sparse_samples_give_no_momentum():
    m = fs.StateModel(fs.load_weights())
    m.start(np.array([1600, 0.7, 0.2, 0.1, 0.3, 0.1]), np.array([1500, 0.6, 0.1, 0.2, 0.2, 0.1]), 3)
    _state(m, 1, 0.0)
    _state(m, 1, 180.0)
    assert _state(m, 1, 210.0).momentum is None  # the only anchor is 210 s old


def test_py4_fights_csv_is_replaced_last(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "download_csv", lambda url: pd.DataFrame({"OUTCOME": ["W/L"]}))
    monkeypatch.setattr(data, "download", lambda url: b"")
    monkeypatch.setattr(data, "to_fights", lambda r, e: (pd.DataFrame({"x": [1]}), 0))
    for name in ("to_fight_stats", "to_fighters", "parse_odds_arff"):
        monkeypatch.setattr(data, name, lambda t: pd.DataFrame({"x": [1]}))
    order = []
    real = data.os.replace
    monkeypatch.setattr(data.os, "replace", lambda s, d: (order.append(Path(d).name), real(s, d))[1])
    data.fetch_all(tmp_path)
    assert order[-1] == "fights.csv"


def _item(name, ml):
    side = lambda n, i: {"moneyLine": ml + n, "athlete": {"$ref": f"http://x/athletes/{i}?l=en"}}
    return {"provider": {"name": name}, "homeAthleteOdds": side(0, 1), "awayAthleteOdds": side(10, 2)}


def test_py5_moneylines_come_from_draftkings_not_the_first_book():
    odds = {"items": [_item("Other Book", -300), _item("DraftKings", -150)]}
    assert espn.parse_moneylines(odds) == {"1": -150.0, "2": -140.0}
    assert espn.parse_moneylines({"items": [_item("Other Book", -300)]}) == {}


def test_py6_a_plays_page_cached_mid_card_is_refetched_after_it_ends():
    live_page = json.dumps({"items": [{"wallclock": 1000.0, "type": {"text": "Knockdown"}}]})
    done = json.dumps(
        {"items": [{"wallclock": 1000.0}, {"wallclock": 1100.0, "type": {"text": "Fight Over"}}]}
    )
    assert inplay_data.empty_plays("https://x/plays", live_page, received=1200.0)
    assert not inplay_data.empty_plays("https://x/plays", done, received=1200.0)
    assert not inplay_data.empty_plays("https://x/plays", live_page, received=1e6)  # old archive, no end play


@pytest.mark.parametrize(("raw", "expected"), [(1.0, 0.01), (1, 0.01), (0.42, 0.42), (42, 0.42)])
def test_py7_bare_close_one_is_one_cent(raw, expected):
    assert inplay_data.candle({"end_period_ts": 60, "yes_ask": {"close": raw}})[2] == expected


def test_py8_zero_size_no_level_does_not_move_the_ask(tmp_path):
    import sqlite3

    c = sqlite3.connect(":memory:")
    c.executescript("create table snapshots(received real,url text,payload blob);")
    url = inplay_data.API + "/markets/T"
    market = {"market": {"ticker": "T", "status": "active"}}
    book = {"orderbook_fp": {"yes_dollars": [["0.40", "5"]], "no_dollars": [["0.55", "3"], ["0.90", "0"]]}}
    c.execute("insert into snapshots values(1,?,?)", (url, json.dumps(market)))
    c.execute("insert into snapshots values(2,?,?)", (url + "/orderbook", json.dumps(book)))
    assert inplay_data.depth_history(c, "T")[-1]["ask"] == pytest.approx(0.45)
    c.close()


def test_py10_us_evening_card_uses_the_new_york_date(monkeypatch):
    seen = []
    lm = SimpleNamespace(
        resolve=lambda n: n, known=lambda n: True, model=None,
        matchup=lambda a, b, when: (seen.append(when) or (0.6, 0.6, None)),
    )  # fmt: skip
    monkeypatch.setattr(live, "reasons", lambda *a: ("", ""))
    card = pd.DataFrame([{"state": "pre", "start": pd.Timestamp("2026-01-02T02:00Z"), "fight_id": "1", "event": "E",
                          "weight_class": "", "bout_order": 1, "fighter_1": "A", "fighter_2": "B", "ml_1": np.nan, "ml_2": np.nan}])  # fmt: skip
    live.make_picks(card, lm, pd.Timestamp("2026-01-01", tz="UTC"))
    assert seen == [pd.Timestamp("2026-01-01")]
