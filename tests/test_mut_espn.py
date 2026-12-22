"""Mutation-driven checks on the ESPN feed parsing, the live scorer and the next.json card window.
Expected values are worked by hand from the feed shapes ESPN serves."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer import espn, site
from ufc_analyzer.evaluate import score_live, summarize_one
from ufc_analyzer.live import LOG_COLUMNS

spec = importlib.util.spec_from_file_location(
    "live_eval_mut", Path(__file__).parents[1] / "scripts" / "ufc_live_eval.py"
)
live_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live_eval)

# ------------------------------------------------------------ the scoreboard


def _fighter(name, order, fid="1"):
    return {"id": fid, "order": order, "athlete": {"displayName": name}}


def _comp(fid="100", fighters=None, **kw):
    base = {
        "id": fid,
        "date": "2030-02-03T20:00Z",
        "type": {"abbreviation": "FLW"},
        "status": {"type": {"state": "pre"}},
        "competitors": fighters or [_fighter("Ann", 1, "11"), _fighter("Bea", 2, "22")],
    }
    return {**base, **kw}


def _board(*comps, **kw):
    return {
        "events": [
            {"id": "9", "name": "UFC Test", "date": "2030-02-03T18:00Z", "competitions": list(comps), **kw}
        ]
    }


def test_fighters_follow_order_not_list_position_and_ids_follow_names():
    card = espn.parse_card(_board(_comp(fighters=[_fighter("Bea", 2, "22"), _fighter("Ann", 1, "11")])))
    row = card.iloc[0]
    assert (row.fighter_1, row.fighter_2, row.id_1, row.id_2) == ("Ann", "Bea", "11", "22")


def test_missing_order_keeps_listed_order():
    fighters = [
        {"id": "2", "athlete": {"displayName": "Zed"}},
        {"id": "1", "athlete": {"displayName": "Abe"}},
    ]
    row = espn.parse_card(_board(_comp(fighters=fighters))).iloc[0]
    assert (row.fighter_1, row.fighter_2) == ("Zed", "Abe")


def test_a_missing_order_sorts_as_zero_before_order_one():
    fighters = [_fighter("Second", 1, "2"), {"id": "1", "athlete": {"displayName": "First"}}]
    row = espn.parse_card(_board(_comp(fighters=fighters))).iloc[0]
    assert (row.fighter_1, row.id_1) == ("First", "1")


def test_ids_are_stripped_strings_and_blank_or_missing_ids_are_none():
    fighters = [_fighter("Ann", 1, " 11 "), {"order": 2, "id": "  ", "athlete": {"displayName": "Bea"}}]
    row = espn.parse_card(_board(_comp(fighters=fighters))).iloc[0]
    assert row.id_1 == "11" and row.id_2 is None
    fighters = [_fighter("Ann", 1, 11), {"order": 2, "athlete": {"displayName": "Bea"}}]
    row = espn.parse_card(_board(_comp(fighters=fighters))).iloc[0]
    assert row.id_1 == "11" and row.id_2 is None


def test_fight_and_event_ids_are_stripped_strings_and_zero_is_a_valid_event_id():
    board = _board(_comp(fid=" 100 "))
    board["events"][0]["id"] = 0
    row = espn.parse_card(board).iloc[0]
    assert (row.event_id, row.fight_id) == ("0", "100")


def test_bout_order_counts_up_in_listed_order_and_columns_are_fixed():
    card = espn.parse_card(_board(_comp("1"), _comp("2"), _comp("3")))
    assert card["bout_order"].tolist() == [0, 1, 2] and card["fight_id"].tolist() == ["1", "2", "3"]
    assert list(card.columns) == espn.CARD_COLUMNS
    assert list(espn.parse_card({}).columns) == espn.CARD_COLUMNS


def test_card_fields_come_from_the_right_place():
    row = espn.parse_card(_board(_comp())).iloc[0]
    assert (row.event, row.weight_class, row.state, row.event_id) == ("UFC Test", "FLW", "pre", "9")


def test_missing_weight_class_and_state_are_blank():
    row = espn.parse_card(_board(_comp(type={}, status={}))).iloc[0]
    assert row.weight_class == "" and row.state == ""


def test_start_uses_the_bout_date_then_the_event_date_when_blank_or_missing():
    for blank in ("", None):
        row = espn.parse_card(_board(_comp(date=blank))).iloc[0]
        assert row.start == pd.Timestamp("2030-02-03T18:00Z")
    comp = _comp()
    del comp["date"]
    assert espn.parse_card(_board(comp)).iloc[0].start == pd.Timestamp("2030-02-03T18:00Z")
    assert espn.parse_card(_board(_comp())).iloc[0].start == pd.Timestamp("2030-02-03T20:00Z")


def test_start_is_converted_to_utc_and_a_naive_stamp_is_utc():
    row = espn.parse_card(_board(_comp(date="2030-02-03T20:00:00-05:00"))).iloc[0]
    assert row.start == pd.Timestamp("2030-02-04T01:00Z") and str(row.start.tz) == "UTC"
    row = espn.parse_card(_board(_comp(date="2030-02-03T20:00:00"))).iloc[0]
    assert row.start == pd.Timestamp("2030-02-03T20:00Z")


def test_an_unreadable_date_becomes_nat_instead_of_raising():
    row = espn.parse_card(_board(_comp(date="soon"), date="also soon")).iloc[0]
    assert pd.isna(row.start)


@pytest.mark.parametrize(
    "bad",
    [
        _comp(id=" "),
        _comp(id=None),
        _comp(fighters=[_fighter("Ann", 1)]),
        _comp(fighters=[_fighter("A", 1), _fighter("B", 2), _fighter("C", 3)]),
        _comp(fighters=[_fighter("Ann", 1), {"id": "2", "order": 2}]),
        _comp(fighters=[_fighter("Ann", 1), {"id": "2", "order": 2, "athlete": "Bea"}]),
        _comp(fighters=[_fighter("Ann", 1), _fighter("  ", 2)]),
        _comp(fighters=[_fighter("Ann", 1), _fighter(None, 2)]),
        _comp(fighters=[_fighter("Ann", 1), _fighter(7, 2)]),
        _comp(fighters="Ann vs Bea"),
        "not a bout",
    ],
)
def test_one_incomplete_bout_drops_the_whole_event_but_not_the_next(bad, capsys):
    board = _board(_comp("1"), bad)
    board["events"].append({"id": "10", "name": "UFC Good", "competitions": [_comp("7")]})
    card = espn.parse_card(board)
    assert card["event_id"].tolist() == ["10"] and card["fight_id"].tolist() == ["7"]
    assert "UFC Test" in capsys.readouterr().out


def test_event_without_id_or_with_bad_competitions_is_skipped():
    for event in ({"name": "x", "competitions": [_comp()]}, {"id": "1", "competitions": "no"}):
        assert espn.parse_card({"events": [event]}).empty
    assert espn.parse_card({"events": None}).empty
    # an event with no bouts at all is not incomplete, it just has no rows
    assert espn.parse_card({"events": [{"id": "1", "competitions": []}]}).empty


def test_non_object_scoreboard_raises():
    with pytest.raises(TypeError):
        espn.parse_card([])


# ------------------------------------------------------------ the odds


def _item(home, away, provider="DraftKings", **kw):
    def side(athlete, ml):
        return {"athlete": {"$ref": f"http://x/athletes/{athlete}?lang=en"}, "moneyLine": ml}

    item = {"homeAthleteOdds": side(*home), "awayAthleteOdds": side(*away), **kw}
    if provider is not None:
        item["provider"] = {"name": provider}
    return item


def test_moneylines_keep_the_american_sign_and_each_athletes_own_price():
    odds = {"items": [_item(("11", -250), ("22", 190))]}
    assert espn.parse_moneylines(odds) == {"11": -250.0, "22": 190.0}


def test_a_zero_price_is_kept_but_a_null_price_is_not():
    assert espn.parse_moneylines({"items": [_item(("1", 0), ("2", 150))]}) == {"1": 0.0, "2": 150.0}
    assert espn.parse_moneylines({"items": [_item(("1", None), ("2", 150))]}) == {}


@pytest.mark.parametrize("name", ["DraftKings", "draft kings", "DRAFTKINGS Sportsbook"])
def test_draftkings_matches_in_any_case_and_spacing(name):
    assert espn.parse_moneylines({"items": [_item(("1", -110), ("2", 100), provider=name)]}) == {
        "1": -110,
        "2": 100,
    }


def test_other_providers_are_skipped_and_a_nameless_feed_is_taken():
    other = _item(("1", -500), ("2", 400), provider="FanDuel")
    dk = _item(("1", -110), ("2", -110))
    assert espn.parse_moneylines({"items": [other, dk]}) == {"1": -110, "2": -110}
    assert espn.parse_moneylines({"items": [other]}) == {}
    assert espn.parse_moneylines({"items": [_item(("1", -300), ("2", 250), provider=None)]}) == {
        "1": -300,
        "2": 250,
    }
    unnamed = _item(("1", -300), ("2", 250), provider=None, provider_note=1)
    unnamed["provider"] = {}
    assert espn.parse_moneylines({"items": [unnamed]}) == {"1": -300, "2": 250}


def test_an_incomplete_item_is_passed_over_for_the_next_complete_one():
    half = _item(("1", -300), ("2", None))
    full = _item(("1", -280), ("2", 230))
    assert espn.parse_moneylines({"items": [half, full]}) == {"1": -280, "2": 230}
    first, second = _item(("1", -1), ("2", 2)), _item(("1", -9), ("2", 9))
    assert espn.parse_moneylines({"items": [first, second]}) == {"1": -1, "2": 2}


def test_athlete_id_is_read_from_the_ref_and_junk_refs_are_dropped():
    item = _item(("12345", -150), ("67890", 130))
    item["homeAthleteOdds"]["athlete"]["$ref"] = "http://x/v2/athletes/12345"
    assert espn.parse_moneylines({"items": [item]}) == {"12345": -150, "67890": 130}
    item["awayAthleteOdds"]["athlete"]["$ref"] = "http://x/teams/9"
    assert espn.parse_moneylines({"items": [item]}) == {}
    assert (
        espn.parse_moneylines({"items": [_item(("5", -1), ("5", 1))]}) == {}
    )  # one athlete twice is not a pair


@pytest.mark.parametrize("odds", [None, [], "x", {}, {"items": None}, {"items": []}])
def test_no_usable_odds_give_an_empty_dict(odds):
    assert espn.parse_moneylines(odds) == {}


def test_fetch_card_gives_each_fighter_their_own_line_whatever_the_home_away_order(monkeypatch):
    board = _board(_comp(fighters=[_fighter("Ann", 1, "11"), _fighter("Bea", 2, "22")]))
    odds = {"items": [_item(("22", 190), ("11", -250))]}  # ESPN's home side is the second fighter
    monkeypatch.setattr(espn, "get_json", lambda url, timeout=30: board if "scoreboard" in url else odds)
    card = espn.fetch_card()
    assert (card.ml_1[0], card.ml_2[0]) == (-250.0, 190.0)


def test_fetch_card_asks_for_the_odds_of_this_event_and_fight(monkeypatch):
    seen = []

    def fake(url, timeout=30):
        seen.append(url)
        if "scoreboard" in url:
            return _board(_comp("100"))
        raise OSError

    monkeypatch.setattr(espn, "get_json", fake)
    card = espn.fetch_card()
    assert seen[1].endswith("/events/9/competitions/100/odds")
    assert math.isnan(card.ml_1[0]) and math.isnan(card.ml_2[0])


def test_fetch_card_leaves_nan_for_a_fighter_without_an_id(monkeypatch):
    fighters = [{"order": 1, "athlete": {"displayName": "Ann"}}, _fighter("Bea", 2, "22")]
    odds = {"items": [_item(("22", 150), ("33", -170))]}
    monkeypatch.setattr(
        espn,
        "get_json",
        lambda url, timeout=30: _board(_comp(fighters=fighters)) if "scoreboard" in url else odds,
    )
    card = espn.fetch_card()
    assert math.isnan(card.ml_1[0]) and card.ml_2[0] == 150.0


# ------------------------------------------------------------ scoring


def _picks(events, **cols):
    n = len(events)
    base = {
        "p_model": [0.8] * n, "result": [1.0] * n, "event": events,
        "date": pd.to_datetime([f"2030-01-{i + 1:02d}" for i in range(n)]), "p_b": [0.6] * n,
    }  # fmt: skip
    return pd.DataFrame({**base, **cols})


def test_summarize_one_on_a_worked_example():
    out = summarize_one(np.array([0.5, 0.9, 0.2]), np.array([1.0, 1.0, 0.0]))
    assert out["accuracy"] == 1.0  # 0.5 counts as a pick for fighter 1
    assert out["brier"] == pytest.approx((0.25 + 0.01 + 0.04) / 3)
    assert out["log_loss"] == pytest.approx(-(math.log(0.5) + math.log(0.9) + math.log(0.8)) / 3)


def test_score_live_empty_has_only_counts():
    assert score_live(_picks([]), {"b": "p_b"}) == {"n": 0, "events": 0}


def test_score_live_counts_rows_events_and_dates():
    picks = _picks(["A", "A", "B"], date=pd.to_datetime(["2030-03-05", "2030-01-02", "2030-02-01"]))
    out = score_live(picks, {"b": "p_b"})
    assert (out["n"], out["events"], out["start"], out["end"]) == (3, 2, "2030-01-02", "2030-03-05")


@pytest.mark.parametrize("events,interval", [(4, False), (5, True)])
def test_interval_needs_five_events_with_a_benchmark(events, interval):
    picks = _picks([f"E{i}" for i in range(events)], result=[1.0, 0.0, 1.0, 1.0, 0.0][:events])
    block = score_live(picks, {"b": "p_b"})["b"]
    assert ("paired_vs_model" in block) is interval


def test_events_are_counted_on_the_benchmark_rows_only():
    nan = float("nan")
    picks = _picks(["A", "B", "C", "D", "E", "F"], p_b=[0.6, 0.6, 0.6, 0.6, 0.6, nan])
    block = score_live(picks, {"b": "p_b"})["b"]
    assert (block["n"], block["events"]) == (5, 5) and "paired_vs_model" in block
    only_four = _picks(["A", "B", "C", "D", "E", "F"], p_b=[0.6, 0.6, 0.6, 0.6, nan, nan])
    block = score_live(only_four, {"b": "p_b"})["b"]
    assert (block["n"], block["events"]) == (4, 4) and "paired_vs_model" not in block


def test_a_missing_benchmark_rescores_the_model_on_the_same_rows():
    nan = float("nan")
    picks = _picks(["A", "B"], p_model=[0.9, 0.2], result=[1.0, 1.0], p_b=[0.6, nan])
    out = score_live(picks, {"b": "p_b"})
    assert out["model"]["accuracy"] == 0.5 and out["b"]["model"]["accuracy"] == 1.0
    assert out["b"]["benchmark"]["accuracy"] == 1.0 and out["b"]["n"] == 1


def test_a_benchmark_nobody_has_is_just_a_count():
    out = score_live(_picks(["A"], p_b=[float("nan")]), {"b": "p_b"})
    assert out["b"] == {"n": 0, "events": 0}


def test_the_interval_is_model_minus_benchmark():
    # the model is right and confident on every fight, the benchmark is always on the wrong side
    events = [f"E{i}" for i in range(6)]
    picks = _picks(events, p_model=[0.9] * 6, p_b=[0.2] * 6)
    d = score_live(picks, {"b": "p_b"})["b"]["paired_vs_model"]
    assert d["log_loss"]["delta"] == pytest.approx(math.log(1 / 0.9) - math.log(1 / 0.2))
    assert d["log_loss"]["delta"] < 0 and d["log_loss"]["ci95"][1] < 0
    assert d["accuracy"]["delta"] == 1.0 and d["accuracy"]["ci95"][0] == 1.0
    worse = _picks(events, p_model=[0.2] * 6, p_b=[0.9] * 6)
    d = score_live(worse, {"b": "p_b"})["b"]["paired_vs_model"]
    assert d["log_loss"]["delta"] > 0 and d["log_loss"]["ci95"][0] > 0
    assert d["accuracy"]["delta"] == pytest.approx(-1.0) and d["accuracy"]["ci95"][1] <= 0


# ------------------------------------------------------------ the live pick log


def _log(tmp_path, bouts):
    """bouts: (event, start_utc, a, b, a_won, p_1). Fights come back with the names the other way round."""
    rows, fights = [], []
    for i, (event, start, a, b, a_won, p) in enumerate(bouts):
        day = start[:10]
        rows.append(
            [
                str(i),
                event,
                start,
                "Welterweight",
                0,
                a,
                b,
                p,
                0.5,
                0.5,
                "",
                "",
                True,
                True,
                "",
                "",
                f"{day}T01:00:00Z",
            ]
        )
        fights.append(
            {"fighter_a": b, "fighter_b": a, "date": pd.Timestamp(day), "result": 1.0 - float(a_won)}
        )
    path = tmp_path / "picks.csv"
    pd.DataFrame(rows, columns=LOG_COLUMNS[:17]).reindex(columns=LOG_COLUMNS).to_csv(path, index=False)
    return path, pd.DataFrame(fights)


NOW = pd.Timestamp("2031-01-01", tz="UTC")


def test_result_is_for_fighter_1_even_when_the_results_list_the_names_the_other_way(tmp_path):
    path, fights = _log(tmp_path, [("E", "2030-03-07 22:00:00+00:00", "Aaa One", "Bbb Two", True, 0.7)])
    picks = live_eval.decisive_picks(path, fights, NOW)
    assert picks["result"].tolist() == [1.0] and picks["p_model"].tolist() == [0.7]
    path, fights = _log(tmp_path, [("E", "2030-03-07 22:00:00+00:00", "Aaa One", "Bbb Two", False, 0.7)])
    assert live_eval.decisive_picks(path, fights, NOW)["result"].tolist() == [0.0]


def test_pick_date_is_the_utc_calendar_day_without_a_zone(tmp_path):
    path, fights = _log(tmp_path, [("E", "2030-03-08 01:30:00+00:00", "Aaa One", "Bbb Two", True, 0.7)])
    date = live_eval.decisive_picks(path, fights, NOW)["date"].iloc[0]
    assert date == pd.Timestamp("2030-03-08") and date.tzinfo is None


def test_pending_and_unmatched_picks_are_not_decisive(tmp_path):
    path, fights = _log(
        tmp_path,
        [("E", "2030-03-07 22:00:00+00:00", "Aaa One", "Bbb Two", True, 0.7),
         ("E", "2030-03-07 22:00:00+00:00", "Ccc Three", "Ddd Four", True, 0.7)],
    )  # fmt: skip
    fights = fights.iloc[:1]
    assert len(live_eval.decisive_picks(path, fights, NOW)) == 1
    assert live_eval.decisive_picks(path, fights, pd.Timestamp("2030-03-07 12:00", tz="UTC")).empty


@pytest.mark.parametrize("n,too_few", [(99, True), (100, False)])
def test_note_flips_at_exactly_min_n_picks(tmp_path, n, too_few):
    def name(i, tag):  # digits are not part of a name key
        return tag + "".join(chr(97 + int(d)) for d in str(i))

    bouts = [
        (f"E{i % 7}", "2030-03-07 22:00:00+00:00", name(i, "Aa "), name(i, "Bb "), True, 0.7)
        for i in range(n)
    ]
    path, fights = _log(tmp_path, bouts)
    note = live_eval.evaluate(path, fights, NOW)["note"]
    assert ("too few" in note) is too_few and (f"Only {n} decisive" in note) is too_few


def test_benchmarks_map_each_label_to_its_own_column():
    assert live_eval.BENCHMARKS == {
        "vs_elo": "p_elo_1", "vs_market_at_prediction": "p_market_1", "vs_later_market": "later_p_market_1",
    }  # fmt: skip


# ------------------------------------------------------------ the next.json card window


T0 = pd.Timestamp("2030-02-03T20:00Z")


def _card_log(rows):
    base = {
        "event": "UFC A", "p_1": 0.6, "weight_class": "Flyweight", "p_elo_1": 0.5, "p_market_1": float("nan"),
        "predicted_at": "2030-02-02T20:00:00Z", "status": "no result", "fighter_2": "Other",
    }  # fmt: skip
    frame = pd.DataFrame([{**base, **r} for r in rows])
    frame["fight_id"] = [str(i) for i in range(len(frame))]
    frame["bout_order"] = range(1, len(frame) + 1)
    return frame


def test_a_card_that_started_exactly_a_day_ago_is_still_current_but_not_a_second_older():
    edge = _card_log([{"fighter_1": "Edge", "start": T0 - pd.Timedelta(days=1)}])
    assert site.current_card(edge, T0)["fighter_1"].tolist() == ["Edge"]
    gone = _card_log([{"fighter_1": "Gone", "start": T0 - pd.Timedelta(days=1, seconds=1)}])
    assert site.current_card(gone, T0).empty
    assert json.loads(site.next_json(gone, T0)) == {
        "generated_at": "2030-02-03T20:00:00Z",
        "event": None,
        "fights": [],
    }


def test_same_card_window_is_twelve_hours_from_the_opener_inclusive_either_side():
    start = T0 + pd.Timedelta(hours=1)
    log = _card_log(
        [
            {"fighter_1": "Opener", "start": start},
            {"fighter_1": "At12", "start": start + pd.Timedelta(hours=12), "event": "N1"},
            {"fighter_1": "Past12", "start": start + pd.Timedelta(hours=12, seconds=1), "event": "N2"},
            {"fighter_1": "Earlier", "start": start - pd.Timedelta(hours=1), "event": "N3"},
        ]
    )
    # the opener is the earliest start inside the window, so "Earlier" is the opener and At12 is 13 h away
    assert sorted(site.current_card(log, T0)["fighter_1"]) == ["Earlier", "Opener"]
    log = log.iloc[:3]
    assert sorted(site.current_card(log, T0)["fighter_1"]) == ["At12", "Opener"]


def test_a_later_event_is_not_mixed_in_by_name_alone():
    log = _card_log(
        [
            {"fighter_1": "Now", "start": T0, "event": "UFC A"},
            {"fighter_1": "Later", "start": T0 + pd.Timedelta(days=7), "event": "UFC B"},
        ]
    )
    assert site.current_card(log, T0)["fighter_1"].tolist() == ["Now"]


def test_the_opener_is_the_earliest_start_not_the_first_row():
    log = _card_log(
        [
            {"fighter_1": "Late", "start": T0 + pd.Timedelta(days=7), "event": "UFC B"},
            {"fighter_1": "Soon", "start": T0, "event": "UFC A"},
        ]
    )
    feed = json.loads(site.next_json(log, T0))
    assert feed["event"] == "UFC A" and [f["fighter_1"] for f in feed["fights"]] == ["Soon"]


def test_current_id_replaces_fight_id_so_a_rescheduled_bout_is_listed_once():
    log = _card_log([{"fighter_1": "Ann", "start": T0}, {"fighter_1": "Ann", "start": T0}])
    log["current_id"] = ["same", "same"]
    assert site.current_card(log, T0)["fighter_1"].tolist() == ["Ann"]


def test_a_missing_weight_class_is_blank_and_the_main_event_is_the_last_bout():
    log = _card_log([{"fighter_1": "Open", "start": T0}, {"fighter_1": "Main", "start": T0}])
    log["weight_class"] = [None, None]
    card = site.current_card(log, T0)
    assert card["fighter_1"].tolist() == ["Main", "Open"] and card["weight_class"].tolist() == ["", ""]


def test_next_json_start_is_utc_for_a_zoned_or_naive_stamp_and_now_in_new_york_is_utc_too():
    log = _card_log([{"fighter_1": "Zoned", "start": pd.Timestamp("2030-02-03T21:00-05:00")}])
    feed = json.loads(site.next_json(log, pd.Timestamp("2030-02-03T15:00-05:00")))
    assert (
        feed["fights"][0]["start"] == "2030-02-04T02:00:00Z"
        and feed["generated_at"] == "2030-02-03T20:00:00Z"
    )
    naive = _card_log([{"fighter_1": "Naive", "start": pd.Timestamp("2030-02-03T21:00")}])
    feed = json.loads(site.next_json(naive, pd.Timestamp("2030-02-03T20:00")))
    assert (
        feed["fights"][0]["start"] == "2030-02-03T21:00:00Z"
        and feed["generated_at"] == "2030-02-03T20:00:00Z"
    )


def test_next_json_market_is_null_only_when_missing_and_zero_is_kept():
    log = _card_log([{"fighter_1": "A", "start": T0, "p_market_1": 0.0}, {"fighter_1": "B", "start": T0}])
    fights = json.loads(site.next_json(log, T0))["fights"]
    assert [f["fighter_1"] for f in fights] == ["B", "A"]
    assert (fights[0]["p_market_1"], fights[1]["p_market_1"]) == (None, 0.0)


def test_interval_counts_events_not_fights():
    # six fights but only four cards: resampling four cards is too few
    picks = _picks(["A", "A", "B", "B", "C", "D"], result=[1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    assert "paired_vs_model" not in score_live(picks, {"b": "p_b"})["b"]


def test_next_json_names_the_event_of_the_main_event_when_a_card_was_renamed():
    log = _card_log(
        [
            {"fighter_1": "Open", "start": T0, "event": "UFC Old name"},
            {"fighter_1": "Main", "start": T0 + pd.Timedelta(hours=2), "event": "UFC New name"},
        ]
    )
    feed = json.loads(site.next_json(log, T0))
    assert [f["fighter_1"] for f in feed["fights"]] == ["Main", "Open"] and feed["event"] == "UFC New name"
