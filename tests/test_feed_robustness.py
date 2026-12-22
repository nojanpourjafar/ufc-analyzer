"""The scheduled job against synthetic ESPN feeds: a bad feed must never log a wrong or duplicate pick."""

import copy
import json
import sys
import urllib.error
from pathlib import Path

import pandas as pd
import pytest
from test_live_site import _tables

from scripts import ufc_live
from ufc_analyzer import espn, site
from ufc_analyzer.live import read_log, train_live

FEEDS = Path(__file__).parent / "fixtures" / "feeds"
START = pd.Timestamp("2099-03-14T22:00Z")


@pytest.fixture(scope="module")
def model():
    tables = _tables()
    return tables, train_live(tables)


def board():
    return json.loads((FEEDS / "scoreboard.json").read_text())


def line(home, away, ml_home=-150, ml_away=130):
    text = (FEEDS / "odds.json").read_text().replace("{home}", home).replace("{away}", away)
    odds = json.loads(text)
    item = odds["items"][0]
    item["homeAthleteOdds"]["moneyLine"] = ml_home
    item["awayAthleteOdds"]["moneyLine"] = ml_away
    return odds


def bouts(sb):
    return sb["events"][0]["competitions"]


def run(tmp_path, monkeypatch, model, scoreboard, odds=None, now="2099-03-10T12:00Z"):
    """One run of the job on tmp_path; `odds` maps fight id -> JSON, an exception, or raw text."""
    tables, lm = model
    served = odds or {}

    def get_json(url, timeout=30):
        if url == espn.SCOREBOARD_URL:
            if isinstance(scoreboard, BaseException):
                raise scoreboard
            if isinstance(scoreboard, str):
                return json.loads(scoreboard)
            return copy.deepcopy(scoreboard)
        fight_id = url.split("/competitions/")[1].split("/")[0]
        if fight_id not in served:
            raise urllib.error.HTTPError(url, 404, "no odds", {}, None)
        reply = served[fight_id]
        if isinstance(reply, BaseException):
            raise reply
        return reply

    monkeypatch.setattr(espn, "get_json", get_json)
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: pd.Timestamp(now))
    monkeypatch.setattr(ufc_live, "load_tables", lambda _: tables)
    monkeypatch.setattr(ufc_live, "train_live", lambda _: lm)
    monkeypatch.setattr(ufc_live, "run_backtest", lambda _: None)
    monkeypatch.setattr(ufc_live.site, "build", lambda *a, **k: [])
    log = tmp_path / "predictions" / "picks.csv"
    monkeypatch.setattr(
        sys, "argv", ["ufc_live.py", "--no-fetch", "--data-dir", str(tmp_path / "data"), "--log", str(log)]
    )
    ufc_live.main()
    return read_log(log) if log.exists() else pd.DataFrame()


def both_odds():
    return {"7001": line("11", "12"), "7002": line("13", "14", 200, -250)}


def test_clean_card_logs_each_bout_once_with_both_prices(tmp_path, monkeypatch, model):
    first = run(tmp_path, monkeypatch, model, board(), both_odds())
    again = run(tmp_path, monkeypatch, model, board(), both_odds())
    assert sorted(first["fight_id"]) == ["7001", "7002"] and len(again) == 2
    by_id = first.set_index("fight_id")
    assert (by_id.loc["7001", "ml_1"], by_id.loc["7001", "ml_2"]) == (-150, 130)
    assert (by_id.loc["7002", "ml_1"], by_id.loc["7002", "ml_2"]) == (200, -250)
    assert by_id["p_market_1"].between(0, 1).all()


def test_odds_missing_zero_or_one_sided_log_pick_without_market(tmp_path, monkeypatch, model):
    one_sided = line("11", "12")
    del one_sided["items"][0]["awayAthleteOdds"]
    odds = {"7001": one_sided, "7002": line("13", "14", 0, 0)}
    log = run(tmp_path, monkeypatch, model, board(), odds).set_index("fight_id")
    assert len(log) == 2 and log["p_market_1"].isna().all()
    assert log["p_1"].between(0, 1).all()


def test_odds_http_500_and_timeout_do_not_stop_picks(tmp_path, monkeypatch, model):
    odds = {"7001": urllib.error.HTTPError("u", 500, "boom", {}, None), "7002": TimeoutError()}
    log = run(tmp_path, monkeypatch, model, board(), odds)
    assert sorted(log["fight_id"]) == ["7001", "7002"] and log["p_market_1"].isna().all()


def test_odds_malformed_json_does_not_stop_picks(tmp_path, monkeypatch, model):
    odds = {"7001": json.JSONDecodeError("bad", "{", 1), "7002": line("13", "14")}
    log = run(tmp_path, monkeypatch, model, board(), odds)
    assert sorted(log["fight_id"]) == ["7001", "7002"]


@pytest.mark.parametrize(
    "malformed", [None, {"items": None}, {"items": [None]}], ids=["null", "null-items", "null-item"]
)
def test_bad_odds_shape_drops_only_affected_market(tmp_path, monkeypatch, model, malformed):
    odds = both_odds() | {"7001": malformed}
    log = run(tmp_path, monkeypatch, model, board(), odds)
    assert sorted(log["fight_id"]) == ["7001", "7002"]
    by_id = log.set_index("fight_id")
    assert by_id.loc["7001", ["ml_1", "ml_2", "p_market_1"]].isna().all()
    assert (by_id.loc["7002", "ml_1"], by_id.loc["7002", "ml_2"]) == (200, -250)
    assert 0 < by_id.loc["7002", "p_market_1"] < 1


@pytest.mark.parametrize(
    "feed",
    [
        urllib.error.HTTPError("u", 500, "boom", {}, None),
        TimeoutError(),
        json.JSONDecodeError("x", "{", 1),
        KeyError("athlete"),
        AttributeError("get"),
    ],
    # HTTPError breaks pytest id generation on 3.10
    ids=["http500", "timeout", "bad-json", "missing-key", "bad-object"],
)
def test_scoreboard_failure_logs_nothing_and_job_completes(tmp_path, monkeypatch, model, feed, capsys):
    assert run(tmp_path, monkeypatch, model, feed).empty
    assert "Site:" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["{}", '{"events": []}', '{"events": [{"id": "1", "competitions": []}]}'])
def test_empty_card_logs_nothing(tmp_path, monkeypatch, model, text):
    assert run(tmp_path, monkeypatch, model, text).empty


@pytest.mark.parametrize("text", ["[]", "null", '{"events": null}'])
def test_unexpected_scoreboard_shape_does_not_crash_or_log(tmp_path, monkeypatch, model, text):
    assert run(tmp_path, monkeypatch, model, text).empty


def test_scoreboard_event_missing_id_does_not_crash_or_log(tmp_path, monkeypatch, model):
    sb = board()
    del sb["events"][0]["id"]
    assert run(tmp_path, monkeypatch, model, sb, both_odds()).empty


@pytest.mark.parametrize(
    "fighter",
    [
        None,
        {},
        {"athlete": None},
        {"athlete": []},
        {"athlete": {}},
        {"athlete": {"displayName": None}},
        {"athlete": {"displayName": "  "}},
        {"athlete": {"displayName": 42}},
    ],
)
def test_bad_fighter_blocks_whole_event_until_complete(tmp_path, monkeypatch, model, fighter, capsys):
    sb = board()
    bouts(sb)[1]["competitors"][1] = fighter
    assert run(tmp_path, monkeypatch, model, sb).empty
    output = capsys.readouterr().out
    assert sb["events"][0]["name"] in output and "Site:" in output
    log = run(tmp_path, monkeypatch, model, board())
    assert sorted(log["fight_id"]) == ["7001", "7002"]


@pytest.mark.parametrize("missing", ["competitor", "id", "athlete", "displayName"])
def test_incomplete_event_is_named_and_healthy_event_still_logs(
    tmp_path, monkeypatch, model, missing, capsys
):
    sb = board()
    sb["events"].append({"id": "701", "name": "Healthy", "competitions": [bouts(sb).pop()]})
    bout = bouts(sb)[0]
    if missing == "competitor":
        bout["competitors"].pop()
    elif missing == "id":
        del bout["id"]
    elif missing == "athlete":
        del bout["competitors"][0]["athlete"]
    else:
        del bout["competitors"][0]["athlete"]["displayName"]
    log = run(tmp_path, monkeypatch, model, sb)
    assert log["fight_id"].tolist() == ["7002"]
    diagnostics = [line for line in capsys.readouterr().out.splitlines() if "incomplete" in line.lower()]
    assert len(diagnostics) == 1 and sb["events"][0]["name"] in diagnostics[0]


def test_bout_listed_twice_logs_once(tmp_path, monkeypatch, model):
    sb = board()
    bouts(sb).append(copy.deepcopy(bouts(sb)[0]))
    log = run(tmp_path, monkeypatch, model, sb, both_odds())
    assert sorted(log["fight_id"]) == ["7001", "7002"]


def test_bout_listed_twice_with_fighters_flipped_logs_once(tmp_path, monkeypatch, model):
    sb = board()
    dup = copy.deepcopy(bouts(sb)[0])
    dup["id"] = "7003"
    for c in dup["competitors"]:
        c["order"] = 3 - c["order"]
    bouts(sb).append(dup)
    log = run(tmp_path, monkeypatch, model, sb, both_odds() | {"7003": line("11", "12")})
    assert len(log) == 2
    path = tmp_path / "predictions/picks.csv"
    before = path.read_bytes()
    run(tmp_path, monkeypatch, model, sb, both_odds() | {"7003": line("11", "12")})
    assert path.read_bytes() == before


def test_event_already_started_is_skipped_whole(tmp_path, monkeypatch, model):
    log = run(tmp_path, monkeypatch, model, board(), both_odds(), now="2099-03-14T22:30Z")
    assert log.empty


def test_one_live_bout_blocks_the_whole_event(tmp_path, monkeypatch, model):
    sb = board()
    bouts(sb)[1]["status"]["type"]["state"] = "in"
    assert run(tmp_path, monkeypatch, model, sb, both_odds()).empty


def test_nicknamed_accented_or_jr_rename_is_not_a_new_pick(tmp_path, monkeypatch, model):
    run(tmp_path, monkeypatch, model, board(), both_odds())
    sb = board()
    names = {"Joao Alpha": "João Alpha Jr.", "Ben Beta": 'Ben "The Bee" Beta'}
    for c in bouts(sb)[0]["competitors"]:
        c["athlete"]["displayName"] = names[c["athlete"]["displayName"]]
    log = run(tmp_path, monkeypatch, model, sb, both_odds())
    assert len(log) == 2
    assert len(site.current_card(log, START, espn.parse_card(sb))) == 2


def test_cancelled_then_replaced_opponent_is_a_new_pick_and_old_stays(tmp_path, monkeypatch, model):
    run(tmp_path, monkeypatch, model, board(), both_odds())
    sb = board()
    bouts(sb)[0]["competitors"][1] = {"id": "15", "order": 2, "athlete": {"displayName": "Eli Epsilon"}}
    log = run(tmp_path, monkeypatch, model, sb, {"7001": line("11", "15"), "7002": line("13", "14")})
    assert sorted(log["fighter_2"]) == ["Ben Beta", "Dan Delta", "Eli Epsilon"]
    # the later run drops the cancelled bout: the original pick is kept, nothing is rewritten
    bouts(sb).pop(0)
    assert len(run(tmp_path, monkeypatch, model, sb, both_odds())) == 3


def test_cancelled_bout_readded_with_original_pair_keeps_first_pick(tmp_path, monkeypatch, model):
    first = run(tmp_path, monkeypatch, model, board(), both_odds())
    sb = board()
    bouts(sb).pop(0)
    run(tmp_path, monkeypatch, model, sb, both_odds())
    back = run(tmp_path, monkeypatch, model, board(), both_odds(), now="2099-03-12T12:00Z")
    assert len(back) == 2
    assert (
        back.set_index("fight_id").loc["7001", "predicted_at"]
        == first.set_index("fight_id").loc["7001", "predicted_at"]
    )


def test_card_renamed_or_rescheduled_does_not_duplicate_picks(tmp_path, monkeypatch, model):
    run(tmp_path, monkeypatch, model, board(), both_odds())
    sb = board()
    sb["events"][0]["name"] = "UFC 900: Renamed"
    for comp in bouts(sb):
        comp["date"] = comp["date"].replace("03-14", "03-21")
    log = run(tmp_path, monkeypatch, model, sb, both_odds())
    assert len(log) == 2


def test_same_fighter_on_two_bouts_is_not_dropped_or_merged(tmp_path, monkeypatch, model):
    sb = board()
    bouts(sb)[1]["competitors"][0] = copy.deepcopy(bouts(sb)[0]["competitors"][0])
    log = run(tmp_path, monkeypatch, model, sb, both_odds())
    assert sorted(log["fight_id"]) == ["7001", "7002"]


def test_failed_append_leaves_log_intact(tmp_path, monkeypatch, model):
    run(tmp_path, monkeypatch, model, board(), both_odds())
    path = tmp_path / "predictions" / "picks.csv"
    before = path.read_bytes()
    sb = board()
    bouts(sb)[0]["competitors"][1] = {"id": "15", "order": 2, "athlete": {"displayName": "Eli Epsilon"}}

    def boom(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", boom)
    with pytest.raises(OSError, match="disk full"):
        run(tmp_path, monkeypatch, model, sb, both_odds())
    assert path.read_bytes() == before


def test_rescheduled_card_with_new_ids_does_not_duplicate_picks(tmp_path, monkeypatch, model):
    run(tmp_path, monkeypatch, model, board(), both_odds())
    sb = board()
    sb["events"][0].update(id="701", name="UFC 901: Moved")
    for comp in bouts(sb):
        comp["id"] = str(int(comp["id"]) + 100)
        comp["date"] = comp["date"].replace("03-14", "03-18")
    odds = {"7101": line("11", "12"), "7102": line("13", "14")}
    assert len(run(tmp_path, monkeypatch, model, sb, odds)) == 2
