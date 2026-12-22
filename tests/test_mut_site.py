"""Mutation-driven checks on the public pages: whose probability is shown, which side is the favourite,
the W-L record, matched-fight counts, labels and the next.json feed. Expected values are worked by hand."""

import html as htmllib
import json
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import ufc_live
from ufc_analyzer import site
from ufc_analyzer.backtest import Backtest

NOW = pd.Timestamp("2030-02-03T20:00Z")


def _row(**kw):
    base = {
        "fighter_1": "Ann Alpha", "fighter_2": "Bea Beta", "weight_class": "Flyweight",
        "p_1": 0.30, "p_elo_1": 0.42, "p_market_1": 0.37, "status": "no result", "result_1": float("nan"),
        "rank_from_top": 2,
    }  # fmt: skip
    return SimpleNamespace(**{**base, **kw})


def _log(rows, **common):
    base = {
        "event": "UFC Test", "start": NOW, "p_1": 0.6, "weight_class": "Flyweight", "p_elo_1": 0.5,
        "p_market_1": float("nan"), "predicted_at": "2030-02-02T20:00:00Z", "result_1": float("nan"),
        "status": "no result", "known_1": True, "known_2": True, "edge_1": "", "edge_2": "",
    }  # fmt: skip
    frame = pd.DataFrame([{**base, **common, **r} for r in rows])
    frame["fight_id"] = [str(i) for i in range(len(frame))]
    frame["bout_order"] = range(1, len(frame) + 1)
    return frame


# ------------------------------------------------------------ whose probability is shown


def test_card_shows_fighter_2_with_flipped_model_elo_and_market_in_that_order():
    html = site.fight_card(_row())
    assert '<span class="team-name">Bea Beta</span><span class="big">70%</span>' in html
    assert 'style="width:70.0%"' in html
    cells = re.findall(r"<dt>([^<]+)</dt><dd>([^<]+)</dd>", html)
    assert cells == [("Model", "70%"), ("Elo only", "58%"), ("Market", "63%")]


def test_card_shows_fighter_1_unflipped_and_a_tie_goes_to_fighter_1():
    html = site.fight_card(_row(p_1=0.80, p_elo_1=0.66, p_market_1=0.71))
    assert '<span class="team-name">Ann Alpha</span><span class="big">80%</span>' in html
    assert re.findall(r"<dt>[^<]+</dt><dd>([^<]+)</dd>", html) == ["80%", "66%", "71%"]
    tie = site.fight_card(_row(p_1=0.5, p_elo_1=0.45, p_market_1=0.55))
    assert '<span class="team-name">Ann Alpha</span><span class="big">50%</span>' in tie
    assert re.findall(r"<dt>[^<]+</dt><dd>([^<]+)</dd>", tie) == ["50%", "45%", "55%"]


def test_card_without_a_line_says_so_in_the_market_cell_only():
    html = site.fight_card(_row(p_market_1=float("nan")))
    assert re.findall(r"<dt>[^<]+</dt><dd>([^<]+)</dd>", html) == ["70%", "58%", "No line at prediction time"]


@pytest.mark.parametrize("rank, label", [(0, "Main event"), (1, "Co-main"), (2, None)])
def test_card_slot_pill(rank, label):
    html = site.fight_card(_row(rank_from_top=rank))
    assert (f"<span class=pill>{label}</span>" in html) is bool(label)
    assert html.count("class=pill") == (1 if label else 0)


def test_main_event_orders_model_market_elo_and_names_the_pick():
    html = site.main_event(_row())
    assert "Model picks <b>Bea Beta</b> to beat Ann Alpha" in html and "Chance Bea Beta wins" in html
    assert '<span class="big">70%</span>' in html
    assert re.findall(r'cmp-l">([^<]+)</span>.*?cmp-v">([^<]+)<', html) == [
        ("Model", "70%"), ("Market", "63%"), ("Elo only", "58%"),
    ]  # fmt: skip
    assert '<div class="fill " style="width:70.0%">' in html
    assert '<div class="fill mkt" style="width:63.0%">' in html
    assert '<div class="fill elo" style="width:58.0%">' in html


def test_main_event_tie_goes_to_fighter_1():
    html = site.main_event(_row(p_1=0.5, p_elo_1=0.45, p_market_1=0.55))
    assert "Model picks <b>Ann Alpha</b> to beat Bea Beta" in html and "Chance Ann Alpha wins" in html
    assert [v for _, v in re.findall(r'cmp-l">([^<]+)</span>.*?cmp-v">([^<]+)<', html)] == [
        "50%",
        "55%",
        "45%",
    ]


def test_main_event_favourite_fighter_1():
    html = site.main_event(_row(p_1=0.8, p_elo_1=0.66, p_market_1=0.71))
    assert "Model picks <b>Ann Alpha</b> to beat Bea Beta" in html
    assert [v for _, v in re.findall(r'cmp-l">([^<]+)</span>.*?cmp-v">([^<]+)<', html)] == [
        "80%",
        "71%",
        "66%",
    ]


def test_lineup_row_bolds_the_pick_and_orders_model_then_market():
    html = site.lineup_row(_row(rank_from_top=1), market=True)
    assert "Bea Beta</b>" in html and "<b>Ann Alpha" not in html and "Co-main &middot; Flyweight" in html
    assert re.findall(r'class="row-p">([^<]+)<', html) == ["70%", "63%"]
    fav1 = site.lineup_row(_row(p_1=0.8, p_market_1=0.71), market=True)
    assert "<b>Ann Alpha</b>" in fav1 and "<b>Bea Beta</b>" not in fav1
    assert re.findall(r'class="row-p">([^<]+)<', fav1) == ["80%", "71%"]
    assert "Co-main" not in fav1 and "No line" not in html


def test_lineup_row_without_a_line_notes_it_next_to_the_forecast():
    html = site.lineup_row(_row(p_market_1=float("nan")), market=True)
    assert (
        "&middot; No line at prediction time</div>" in html and re.findall(r'row-p">([^<]+)<', html)[1] == "–"
    )


@pytest.mark.parametrize("fn", [site.fight_card, site.main_event, lambda r: site.lineup_row(r, True)])
def test_results_name_the_winner_by_result_1_and_never_for_a_draw(fn):
    won = fn(_row(status="won", result_1=0.0))
    assert "✓ Right: Bea Beta won" in won
    lost = fn(_row(status="lost", result_1=1.0))
    assert "✗ Wrong: Ann Alpha won" in lost and "miss" in lost
    assert "ok" in won
    draw = fn(_row(status="draw", result_1=0.5))
    assert "Draw" in draw and " won" not in draw
    assert "✓" not in draw and "✗" not in draw


def test_result_mark_classes_follow_status():
    assert 'class="result ok">✓ Right' in site._result_mark(_row(status="won", result_1=1.0))
    assert 'class="result miss">✗ Wrong' in site._result_mark(_row(status="lost", result_1=1.0))
    assert 'class="result ">Draw' in site._result_mark(_row(status="draw"))
    assert site._result_mark(_row(status="pending")) == ""


# ------------------------------------------------------------ forecast, debut and edge labels


def test_forecast_label_legacy_versus_versioned():
    legacy = "Picked 2030-01-01 10:20:30 UTC &middot; legacy forecast"
    assert site._forecast(_row(model_version=float("nan"), logged_at="2030-01-01T10:20:30Z")) == legacy
    assert site._forecast(_row(model_version="  ", logged_at="2030-01-01T10:20:30Z")) == legacy
    assert site._forecast(_row(logged_at="2030-01-01T10:20:30Z")) == legacy
    assert site._forecast(_row(model_version="v2.1", logged_at="2030-01-01T10:20:30Z")) == (
        "Picked 2030-01-01 10:20:30 UTC &middot; Model v2.1"
    )
    assert "Model v&lt;2&gt;" in site._forecast(_row(model_version="v<2>"))


def test_forecast_time_prefers_logged_at_then_predicted_at_then_none():
    both = _row(model_version="v1", logged_at="2030-01-01T10:00:00Z", predicted_at="2029-12-01T09:00:00Z")
    assert "2030-01-01 10:00:00" in site._forecast(both)
    only = _row(model_version="v1", logged_at=float("nan"), predicted_at="2029-12-01T09:00:00Z")
    assert site._forecast(only) == "Picked 2029-12-01 09:00:00 UTC &middot; Model v1"
    assert site._forecast(_row(model_version="v1")) == "Model v1"
    offset = _row(model_version="v1", logged_at="2030-01-01T23:30:00-05:00")
    assert "2030-01-02 04:30:00 UTC" in site._forecast(offset)


def test_debut_notes_name_the_right_fighter_and_skip_known_or_missing():
    assert site._debuts(_row(known_1=False, known_2=True)) == (
        '<div class="note">Ann Alpha &middot; possible UFC debut</div>'
    )
    assert site._debuts(_row(known_1=True, known_2=False)) == (
        '<div class="note">Bea Beta &middot; possible UFC debut</div>'
    )
    assert site._debuts(_row(known_1=True, known_2=float("nan"))) == ""
    assert site._debuts(_row()) == ""
    both = site._debuts(_row(known_1=False, known_2=False))
    assert both.index("Ann Alpha") < both.index("Bea Beta")


def test_edges_pair_each_note_with_its_own_fighter_and_escape_it():
    html = site._edges(_row(edge_1="reach <+4>", edge_2="", fighter_1="A & B"))
    assert html == '<p class="edge"><b>A &amp; B</b>: reach &lt;+4&gt;</p>'
    assert site._edges(_row(edge_1=float("nan"), edge_2="wrestling")) == (
        '<p class="edge"><b>Bea Beta</b>: wrestling</p>'
    )
    assert site._edges(_row()) == ""


def test_names_are_escaped_everywhere_on_a_card():
    row = _row(fighter_1="A<b>", fighter_2="C&D", weight_class="W<x>", status="won", result_1=0.0)
    for html in (site.fight_card(row), site.main_event(row), site.lineup_row(row, True)):
        assert "A<b>" not in html and "W<x>" not in html and "C&D" not in html.replace("C&amp;D", "")
        assert "C&amp;D won" in html


# ------------------------------------------------------------ the current card


def test_current_card_orders_by_bout_order_with_main_event_first_and_keeps_the_latest_pairing():
    log = _log(
        [
            {"fighter_1": "Early", "fighter_2": "Opener"},
            {"fighter_1": "Old", "fighter_2": "Pairing"},
            {"fighter_1": "Main", "fighter_2": "Event"},
            {"fighter_1": "New", "fighter_2": "Pairing"},
        ]
    )
    log["fight_id"] = ["a", "b", "c", "b"]
    log["bout_order"] = [1, 2, 5, 2]
    card = site.current_card(log, NOW)
    assert card["fighter_1"].tolist() == ["Main", "New", "Early"]
    assert card["rank_from_top"].tolist() == [0, 1, 2]


def test_current_card_window_and_same_card_rules():
    cards = _log(
        [
            {"fighter_1": "Past", "start": NOW - pd.Timedelta(hours=40), "event": "Old"},
            {"fighter_1": "Late", "start": NOW - pd.Timedelta(hours=23), "event": "Now"},
            {"fighter_1": "Renamed", "start": NOW - pd.Timedelta(hours=20), "event": "Now (renamed)"},
            {"fighter_1": "Far", "start": NOW + pd.Timedelta(hours=40), "event": "Next"},
        ]
    )
    card = site.current_card(cards, NOW)
    assert card["fighter_1"].tolist() == ["Renamed", "Late"]
    # a card that started 40 h ago is gone, the later event is not mixed in
    assert site.current_card(cards.iloc[:1], NOW).empty


def test_current_card_roster_filters_and_renames_the_event():
    log = _log([{"fighter_1": "Ann", "fighter_2": "Bea"}, {"fighter_1": "Cat", "fighter_2": "Dee"}])
    roster = pd.DataFrame(
        {"fighter_1": ["Cat"], "fighter_2": ["Dee"], "event": ["UFC Fresh"], "fight_id": ["1"]}
    )
    roster["start"] = NOW
    card = site.current_card(log, NOW, roster)
    assert card["fighter_1"].tolist() == ["Cat"] and card["event"].tolist() == ["UFC Fresh"]


# ------------------------------------------------------------ home page numbers


def _bt():
    scored = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-05-01", "2018-01-10", "2018-02-10", "2019-03-10", "2019-04-10", "2019-06-10"]),
            "result": [1, 1, 1, 0, 0, 1],
            "p_model": [0.9, 0.7, 0.4, 0.3, 0.6, 0.9],
            "p_elo": [0.9, 0.7, 0.6, 0.6, 0.2, 0.9],
        }
    )  # fmt: skip
    matched = scored.iloc[1:5].assign(p_market=[0.7, 0.4, 0.6, 0.6])
    return Backtest(scored, matched, pd.DataFrame(), 32)


LM = SimpleNamespace(n_fights=1234, trained_through=pd.Timestamp("2030-02-03"))


def test_home_scores_model_elo_and_market_on_the_matched_fights_only():
    html = site.index_page(_log([{"fighter_1": "A", "fighter_2": "B", "p_1": 0.6}]), _bt(), LM, NOW)
    # matched rows: y=[1,1,0,0]; model [.7,.4,.3,.6] -> 2/4, elo [.7,.6,.6,.2] -> 3/4, market [.7,.4,.6,.6] -> 1/4
    assert "4 matched fights, 2018-01-10 to 2019-04-10" in html
    assert "model 50.0% vs bookmakers 25.0%" in html
    assert "<dd>Model 50.0%</dd>" in html
    assert "<dd>Elo alone 75.0% &middot; bookmakers 25.0%</dd>" in html
    assert "refit on all 1,234 fights through Feb 3, 2030" in html


def test_home_live_record_counts_wins_and_losses_but_not_draws_or_pending():
    log = _log(
        [{"fighter_1": f"F{i}", "fighter_2": f"G{i}", "status": s}
         for i, s in enumerate(["won", "won", "won", "lost", "draw", "pending", "no result"])]
    )  # fmt: skip
    html = site.index_page(log, _bt(), LM, NOW)
    assert "<dd>3–1</dd><dd>75% of decided fights</dd>" in html
    assert "3–1 live" in html and "0–0" not in html


def test_record_page_hides_linked_duplicate_rows():
    log = _log(
        [
            {"fighter_1": "Ann", "fighter_2": "Bo", "status": "won"},
            {"fighter_1": "Joan", "fighter_2": "Bo", "status": "duplicate"},
        ]
    )
    html = site.record_page(log, _bt(), NOW)
    assert "Ann vs Bo" in html and "Joan vs Bo" not in html


def test_home_live_record_with_nothing_graded():
    html = site.index_page(_log([{"fighter_1": "A", "fighter_2": "B"}]), _bt(), LM, NOW)
    assert (
        "<dd>0–0</dd><dd>The first card is still to be graded</dd>" in html and "No graded picks yet" in html
    )


def test_home_live_record_loss_only():
    log = _log([{"fighter_1": "A", "fighter_2": "B", "status": "lost"}])
    html = site.index_page(log, _bt(), LM, NOW)
    assert "<dd>0–1</dd><dd>0% of decided fights</dd>" in html and "0–1 live" in html


def test_home_hero_names_the_event_the_time_in_new_york_and_the_fight_count():
    log = _log([{"fighter_1": "A", "fighter_2": "B"}, {"fighter_1": "C", "fighter_2": "D"}], event="UFC <1>")
    html = site.index_page(log, _bt(), LM, NOW)
    assert "<h1>UFC &lt;1&gt;</h1>" in html and "Sun Feb 3, 3:00 PM ET &middot; 2 fights" in html


def test_home_hero_uses_the_first_bout_start_and_only_this_cards_fights():
    log = _log(
        [
            {"fighter_1": "A", "fighter_2": "B", "start": NOW + pd.Timedelta(hours=3)},
            {"fighter_1": "C", "fighter_2": "D"},
            {"fighter_1": "E", "fighter_2": "F", "start": NOW - pd.Timedelta(days=9), "event": "Old"},
        ]
    )
    html = site.index_page(log, _bt(), LM, NOW)
    assert "Sun Feb 3, 3:00 PM ET &middot; 2 fights" in html


def test_when_et_uses_new_york_time_with_daylight_saving():
    assert site.when_et(pd.Timestamp("2030-07-04T00:30Z")) == "Wed Jul 3, 8:30 PM ET"
    assert site.when_et(pd.Timestamp("2030-01-10T03:05Z")) == "Wed Jan 9, 10:05 PM ET"


def test_home_biggest_disagreement_takes_the_model_side_and_the_largest_gap():
    log = _log(
        [
            {"fighter_1": "Ann", "fighter_2": "Bea", "p_1": 0.30, "p_market_1": 0.45},
            {"fighter_1": "Cat", "fighter_2": "Dee", "p_1": 0.60, "p_market_1": 0.55},
            {"fighter_1": "Eve", "fighter_2": "Fay", "p_1": 0.90, "p_market_1": float("nan")},
        ]
    )
    html = site.index_page(log, _bt(), LM, NOW)
    assert "<dt>Biggest disagreement with the market</dt><dd>Bea</dd><dd>model 70%, market 55%</dd>" in html
    log.loc[0, "p_1"] = 0.80
    log.loc[0, "p_market_1"] = 0.60
    html = site.index_page(log, _bt(), LM, NOW)
    assert "<dd>Ann</dd><dd>model 80%, market 60%</dd>" in html
    html = site.index_page(log.assign(fighter_1="A <i> & Co"), _bt(), LM, NOW)
    assert "<dd>A &lt;i&gt; &amp; Co</dd><dd>model 80%, market 60%</dd>" in html


def test_home_drops_the_market_column_until_a_line_exists():
    log = _log([{"fighter_1": "A", "fighter_2": "B"}, {"fighter_1": "C", "fighter_2": "D"}])
    html = site.index_page(log, _bt(), LM, NOW)
    assert 'class="lineup-head no-mkt"' in html and 'class="lineup no-mkt"' in html
    assert "<span>Market</span>" not in html and "Biggest disagreement" not in html
    log["p_market_1"] = [0.4, float("nan")]
    html = site.index_page(log, _bt(), LM, NOW)
    assert 'class="lineup-head"' in html and "<span>Market</span>" in html and 'class="lineup"' in html


def test_home_main_event_is_the_top_bout_and_the_rest_follow_in_order():
    log = _log([{"fighter_1": f"F{i}", "fighter_2": f"G{i}"} for i in range(4)])
    html = site.index_page(log, _bt(), LM, NOW)
    focal, rest = html.split("Rest of the card")
    assert "F3" in focal and "F2" not in focal
    assert [html.index(f"F{i}") for i in (2, 1, 0)] == sorted(html.index(f"F{i}") for i in (2, 1, 0))
    assert "F3" not in rest.split("Track record")[0]


# ------------------------------------------------------------ record page


def _record_log():
    rows = [
        {"fighter_1": "Ann", "fighter_2": "Bea", "p_1": 0.7, "p_elo_1": 0.6, "p_market_1": 0.8,
         "status": "won", "result_1": 1.0, "start": pd.Timestamp("2030-01-10T02:00Z")},
        {"fighter_1": "Cat", "fighter_2": "Dee", "p_1": 0.3, "p_elo_1": 0.55, "p_market_1": float("nan"),
         "status": "lost", "result_1": 1.0, "start": pd.Timestamp("2030-01-20T18:00Z")},
        {"fighter_1": "Eve", "fighter_2": "Fay", "p_1": 0.6, "p_elo_1": 0.4, "p_market_1": 0.45,
         "status": "lost", "result_1": 0.0, "start": pd.Timestamp("2030-01-05T18:00Z")},
        {"fighter_1": "Gus", "fighter_2": "Hal", "p_1": 0.2, "p_elo_1": 0.3, "p_market_1": 0.15,
         "status": "draw", "result_1": 0.5, "start": pd.Timestamp("2030-01-02T18:00Z")},
        {"fighter_1": "Ian", "fighter_2": "Jim", "p_1": 0.5, "p_elo_1": 0.5, "p_market_1": 0.5,
         "status": "no_result", "result_1": float("nan"), "start": pd.Timestamp("2030-01-01T18:00Z")},
    ]  # fmt: skip
    return pd.DataFrame(rows).assign(predicted_at="2030-01-01T00:00:00Z")


def _bt2():
    scored = pd.DataFrame(
        {
            "date": pd.to_datetime(["2018-03-01", "2018-06-01", "2018-09-01", "2019-03-01", "2020-03-01"]),
            "result": [1, 1, 0, 1, 0],
            "p_model": [0.7, 0.4, 0.3, 0.9, 0.1],
            "p_elo": [0.4, 0.6, 0.8, 0.2, 0.1],
        }
    )
    matched = scored.iloc[[0, 3]].assign(p_market=[0.45, 0.8])
    return Backtest(scored, matched, pd.DataFrame(), 32)


def test_record_tiles_score_each_forecast_on_its_own_rows():
    html = site.record_page(_record_log(), _bt2(), NOW)
    tiles = re.findall(
        r'class="label">([^<]+)</div><div class="value">([^<]+)</div><div class="delta">([^<]+)<', html
    )
    # model: y=[1,1,0], p=[.7,.3,.6] -> 1/3; elo p=[.6,.55,.4] -> 3/3; market rows 1 and 3 only: p=[.8,.45], y=[1,0]
    assert tiles == [
        ("Model", "33%", "log loss 0.826, 3 fights"),
        ("Elo only", "100%", "log loss 0.540, 3 fights"),
        ("Market", "100%", "log loss 0.410, 2 fights"),
    ]


def test_record_table_rows_show_the_pick_side_newest_first_with_new_york_dates():
    html = site.record_page(_record_log(), _bt2(), NOW)
    rows = re.findall(r"<tr role=row><td role=cell class=d>.*?</tr>", html)
    assert len(rows) == 5
    dates = [re.search(r"class=d>([^<]+)<", r).group(1) for r in rows]
    assert dates == [
        "Jan 20",
        "Jan 09",
        "Jan 05",
        "Jan 02",
        "Jan 01",
    ]  # Jan 10 02:00 UTC is still Jan 9 in New York
    cells = [re.findall(r"class='?num [mek]'? data-label=\w+>([^<]+)<", r) for r in rows]
    assert cells == [
        ["70%", "45%", "No line at prediction time"],
        ["70%", "60%", "80%"],
        ["60%", "40%", "45%"],
        ["80%", "70%", "85%"],
        ["50%", "50%", "50%"],
    ]
    assert "class=p>Dee<br>" in rows[0] and "class=p>Ann<br>" in rows[1] and "class=p>Eve<br>" in rows[2]
    assert "class=p>Hal<br>" in rows[3] and "class=p>Ian<br>" in rows[4]
    assert "Cat vs Dee" in rows[0]
    assert (
        '<span class="miss"' in rows[0] and '<span class="ok"' in rows[1] and '<span class="miss"' in rows[2]
    )


def test_record_page_status_text_for_unsettled_picks():
    log = _record_log().iloc[:1].assign(status="no_result")
    assert '<span class="note">no result</span>' in site.record_page(log, _bt2(), NOW)
    assert '<span class="note">draw</span>' in site.record_page(log.assign(status="draw"), _bt2(), NOW)
    empty = site.record_page(log.iloc[:0], _bt2(), NOW)
    assert "No fights graded yet" in empty and 'class="tiles"' not in empty


def test_year_table_counts_games_and_odds_per_year():
    html = site.record_page(_record_log(), _bt2(), NOW)
    table = html.split('<table class="years">')[1].split("</table>")[0]
    rows = re.findall(r"<tr><td>(\d{4})</td>(.*?)</tr>", table)
    cells = {y: re.findall(r"<td class=num>([^<]*)</td>", r) for y, r in rows}
    assert cells == {
        "2018": ["3 fights, 1 with odds", "66.7%", "33.3%", "0.0%"],
        "2019": ["1 fights, 1 with odds", "100.0%", "0.0%", "100.0%"],
        "2020": ["1 fights", "100.0%", "100.0%", "–"],
    }
    assert re.findall(r"<th class=num>([^<]+)</th>", table) == ["Fights", "Model", "Elo only", "Market"]


def test_year_chart_hover_data_matches_the_table():
    chart = site.year_chart(_bt2())
    data = json.loads(htmllib.unescape(re.search(r"data-series='([^']*)'", chart).group(1)))
    assert data["labels"] == ["2018", "2019", "2020"]
    assert data["counts"] == ["3 fights, 1 with odds", "1 fights, 1 with odds", "1 fights"]
    assert {s["name"]: s["values"] for s in data["series"]} == {
        "Model": ["66.7%", "100.0%", "100.0%"],
        "Elo only": ["33.3%", "0.0%", "100.0%"],
        "Market": ["0.0%", "100.0%", None],
    }


# ------------------------------------------------------------ rankings


def _rank_fixture():
    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2030-01-01", "2030-02-01", "2030-03-01", "2027-01-01"]),
            "fighter_a": ["Ann", "Ann", "Ann", "Old"],
            "fighter_b": ["Bob", "Cy", "Dee", "Pat"],
            "result": [1.0, 0.5, 0.0, 1.0],
            "weight_class": ["Lightweight Bout", "Lightweight Bout", "Welterweight Bout", "Lightweight Bout"],
        }
    )
    elo = {"Ann": 1600, "Bob": 1550, "Cy": 1520, "Dee": 1700, "Old": 1900, "Pat": 1510}
    hist = SimpleNamespace(elo=SimpleNamespace(rating=elo.__getitem__), names={n: n for n in elo})
    return fights, SimpleNamespace(hist=hist)


def test_rankings_use_latest_division_record_and_elo_order():
    html = site.rankings_page(*_rank_fixture())
    welter = html.split('id="welterweight"')[1].split("</section>")[0]
    light = html.split('id="lightweight"')[1].split("</section>")[0]
    row = r"<tr><td>(\d)</td><td>(\w+)</td>.*?<span>(\d+)</span></div></td><td class=num>([^<]+)</td><td>([^<]+)</td></tr>"
    assert re.findall(row, welter) == [
        ("1", "Dee", "1700", "1–0", "Mar 2030"), ("2", "Ann", "1600", "1–1–1", "Mar 2030"),
    ]  # fmt: skip
    assert re.findall(row, light) == [
        ("1", "Bob", "1550", "0–1", "Jan 2030"), ("2", "Cy", "1520", "0–0–1", "Feb 2030"),
    ]  # fmt: skip
    # nobody who last fought more than two years before the newest fight is listed
    assert "Old" not in html and "Pat" not in html
    assert re.findall(r'style="width:([\d.]+)%"', welter) == ["100.0", "50.0"]
    assert re.findall(r'style="width:([\d.]+)%"', light) == ["25.0", "10.0"]


def test_rankings_escape_fighter_names():
    fights, lm = _rank_fixture()
    lm.hist.names["Dee"] = "Dee <i> & Co"
    assert "<td>Dee &lt;i&gt; &amp; Co</td>" in site.rankings_page(fights, lm)


def test_division_prefers_the_longest_match_and_anchor_is_url_safe():
    assert site.division("Light Heavyweight Bout") == "Light Heavyweight"
    assert site.division("Women's Bantamweight Bout") == "Women's Bantamweight"
    assert site.division("Bantamweight Bout") == "Bantamweight"
    assert site.division("Catch Weight Bout") is None
    assert site.anchor("Women's Strawweight") == "womens-strawweight"


# ------------------------------------------------------------ time machine and next.json


def test_time_machine_keeps_market_by_date_and_sides_and_rounds_without_creating_ties():
    scored = pd.DataFrame(
        {
            "date": pd.to_datetime(["2015-01-01", "2018-01-01", "2018-01-01"]),
            "event": ["UFC One", "UFC Two", "UFC Two"],
            "fighter_a": ["Ann", "Ann", "Cat"],
            "fighter_b": ["Bea", "Bea", "Dee"],
            "p_model": [0.5004, 0.4996, 0.6543],
            "p_elo": [0.2, 0.3333, 0.5],
            "result": [1, 0, 1],
        }
    )
    matched = scored.iloc[:1].assign(p_market=0.6)
    html = site.timemachine_page(Backtest(scored, matched, pd.DataFrame(), 32))
    blob = html.split('id="events">', 1)[1].split("</script>")[0]
    assert json.loads(blob) == [
        ["2018-01-01", "UFC Two", [["Ann", "Bea", 0.4996, 0.333, None, 0], ["Cat", "Dee", 0.654, 0.5, None, 1]]],
        ["2015-01-01", "UFC One", [["Ann", "Bea", 0.5004, 0.2, 0.6, 1]]],
    ]  # fmt: skip
    assert "2 events as the walk-forward" in html


def _feed_log():
    log = _log(
        [
            {"fighter_1": "Ann", "fighter_2": "Bea", "p_1": 0.3, "p_elo_1": 0.4, "p_market_1": 0.35},
            {"fighter_1": "Cat", "fighter_2": "Dee", "p_1": 0.8, "p_elo_1": 0.7, "p_market_1": float("nan"),
             "status": "won", "result_1": 1.0},
        ]
    )  # fmt: skip
    return log


def test_next_json_is_raw_fighter_1_probabilities_main_event_first():
    feed = json.loads(site.next_json(_feed_log(), NOW))
    assert list(feed) == ["generated_at", "event", "fights"] and feed["event"] == "UFC Test"
    main, co = feed["fights"]
    assert list(main) == [
        "fighter_1", "fighter_2", "weight_class", "start", "p_1", "p_elo_1", "p_market_1", "predicted_at", "status",
    ]  # fmt: skip
    assert (main["fighter_1"], main["p_1"], main["p_elo_1"], main["p_market_1"], main["status"]) == (
        "Cat", 0.8, 0.7, None, "won",
    )  # fmt: skip
    assert (co["fighter_1"], co["fighter_2"], co["p_1"], co["p_market_1"]) == ("Ann", "Bea", 0.3, 0.35)
    assert main["start"] == "2030-02-03T20:00:00Z" and feed["generated_at"] == "2030-02-03T20:00:00Z"


# ------------------------------------------------------------ figures, layout and build


def test_figure_pairs_each_theme_with_its_own_image():
    html = site.picture("bankroll", "x")
    assert html.index('class="fig-light" src="figures/bankroll-light.png"') < html.index(
        'class="fig-dark" src="figures/bankroll-dark.png"'
    )
    assert 'bankroll-dark.png" alt="" loading="lazy"></div>' in html
    from ufc_analyzer.layout import STYLE

    assert ".figure .fig-dark { display: none; }" in STYLE
    assert ':root[data-theme="dark"] .figure .fig-light { display: none; }' in STYLE
    dark = STYLE.split("@media (prefers-color-scheme: dark) {\n  :root:not")[1]
    assert ".figure .fig-light { display: none; }" in dark and ".figure .fig-dark { display: block; }" in dark


def test_dark_palette_is_the_same_for_the_system_setting_and_the_toggle():
    from ufc_analyzer.layout import STYLE

    system = STYLE.split("@media (prefers-color-scheme: dark) {")[1].split("}")[0]
    toggle = STYLE.split(':root[data-theme="dark"] .viz-root {')[1].split("}")[0]
    assert " ".join(system.split("{", 1)[1].split()) == " ".join(toggle.split())
    assert "--page: #0b0b0b" in toggle and "--good: #53c556" in toggle and "--page: #f6f7f9" in STYLE


def test_build_writes_each_page_with_its_own_nav_state_and_a_utc_stamp(tmp_path, monkeypatch):
    seen, args = {}, {}
    for name in ("index_page", "record_page", "rankings_page", "timemachine_page", "about_page"):
        monkeypatch.setattr(site, name, lambda *a, _n=name, **k: args.update({_n: a}) or f"<p>BODY {_n}</p>")
    monkeypatch.setattr(
        site, "matchup_page", lambda fights, lm, default: seen.update(default=default) or "<p>BODY mu</p>"
    )
    lm = SimpleNamespace(resolve=lambda n: n.upper())
    local = pd.Timestamp("2030-02-03T15:30:00-05:00")
    log = _feed_log().assign(start=local)
    roster = log.iloc[1:].assign(event="UFC Fresh")  # only Cat vs Dee is still on the card
    written = site.build(tmp_path, {"fights": None}, None, lm, log, local, roster)
    assert [p.name for p in written] == [
        "index.html", "record.html", "rankings.html", "matchup.html", "timemachine.html", "about.html", "next.json",
    ]  # fmt: skip
    assert seen["default"] == ("CAT", "DEE")  # the main event, in the model's spelling
    for name, token in {"index": "index_page", "record": "record_page", "rankings": "rankings_page",
                        "timemachine": "timemachine_page", "about": "about_page", "matchup": "mu"}.items():  # fmt: skip
        text = (tmp_path / f"{name}.html").read_text()
        assert f"BODY {token}" in text or token == "mu" and "BODY mu" in text
        assert f'<a href="{name}.html" class="active" aria-current="page">' in text
        assert text.count("aria-current") == 1
        assert "Updated 2030-02-03 20:30 UTC" in text
    assert "<title>UFC Elo rankings by division</title>" not in (tmp_path / "record.html").read_text()
    feed = json.loads((tmp_path / "api" / "next.json").read_text())
    assert [f["fighter_1"] for f in feed["fights"]] == ["Cat"] and feed["event"] == "UFC Fresh"
    assert args["index_page"][-1] is roster and args["index_page"][-2] == local
    assert args["record_page"][-1] == local and args["record_page"][0] is log
    assert (tmp_path / ".nojekyll").exists()


def test_build_defaults_the_matchup_tool_to_the_main_event(tmp_path, monkeypatch):
    seen = {}
    for name in ("index_page", "record_page", "rankings_page", "timemachine_page", "about_page"):
        monkeypatch.setattr(site, name, lambda *a, **k: "x")
    monkeypatch.setattr(site, "matchup_page", lambda f, lm, default: seen.update(default=default) or "x")
    log = _feed_log()  # Cat vs Dee is the higher bout
    site.build(tmp_path, {"fights": None}, None, SimpleNamespace(resolve=lambda n: n.upper()), log, NOW)
    assert seen["default"] == ("CAT", "DEE")


def test_build_without_a_card_defaults_the_matchup_tool(tmp_path, monkeypatch):
    seen = {}
    for name in ("index_page", "record_page", "rankings_page", "timemachine_page", "about_page"):
        monkeypatch.setattr(site, name, lambda *a, **k: "x")
    monkeypatch.setattr(site, "matchup_page", lambda f, lm, default: seen.update(default=default) or "x")
    site.build(tmp_path, {"fights": None}, None, None, _feed_log().iloc[:0], NOW)
    assert seen["default"] == ("Islam Makhachev", "Arman Tsarukyan")


def test_page_marks_only_the_current_nav_link_and_stamps_the_footer():
    from ufc_analyzer.layout import NAV, page

    html = page("T", "<p>b</p>", "record.html", now=pd.Timestamp("2030-02-03T20:30:00").to_pydatetime())
    assert (
        html.count('class="active"') == 1
        and '<a href="record.html" class="active" aria-current="page">Record</a>' in html
    )
    assert [href for href, _ in NAV][:3] == ["index.html", "ringside.html", "record.html"]
    assert "Updated 2030-02-03 20:30 UTC &middot; Paper trading only" in html
    assert "Updated" not in page("T", "b", "index.html")


# ------------------------------------------------------------ the live script's glue


def test_live_script_hands_the_roster_log_and_clock_to_the_site_build(tmp_path, monkeypatch):
    card = _log([{"fighter_1": "Ann", "fighter_2": "Bea"}])
    sentinel = SimpleNamespace(trained_through=pd.Timestamp("2000-01-01"))
    calls = {}
    graded = _log([{"fighter_1": "Ann", "fighter_2": "Bea"}], status="won")
    monkeypatch.setattr(ufc_live, "load_tables", lambda _: {"fights": "FIGHTS"})
    monkeypatch.setattr(ufc_live, "train_live", lambda t: sentinel)
    monkeypatch.setattr(ufc_live, "fetch_card", lambda: card)
    monkeypatch.setattr(ufc_live, "open_bouts", lambda c, n: pd.Series(True, index=c.index))
    monkeypatch.setattr(ufc_live, "make_picks", lambda c, lm, n: c.iloc[:0])
    monkeypatch.setattr(ufc_live, "append_picks", lambda path, picks: ("LOG", 0))
    monkeypatch.setattr(
        ufc_live, "grade_log", lambda path, log, fights, now: calls.update(g=(log, fights)) or graded
    )
    monkeypatch.setattr(ufc_live, "run_backtest", lambda t: "BT")
    monkeypatch.setattr(ufc_live.site, "build", lambda *a, **k: calls.update(build=(a, k)) or [])
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz: NOW)
    monkeypatch.setattr(
        sys,
        "argv",
        ["ufc_live.py", "--no-fetch", "--log", str(tmp_path / "p.csv"), "--site", str(tmp_path / "s")],
    )
    ufc_live.main()
    assert calls["g"] == ("LOG", "FIGHTS")
    (out, tables, bt, lm, log, now), kw = calls["build"]
    assert (out, bt, lm, log, now) == (tmp_path / "s", "BT", sentinel, graded, NOW) and kw["roster"] is card
    assert tables == {"fights": "FIGHTS"}


# ------------------------------------------------------------ the time machine's own arithmetic


@pytest.mark.skipif(not shutil.which("node"), reason="node missing")
def test_time_machine_script_flips_to_the_pick_and_scores_each_forecast():
    events = [["2020-02-01", "UFC <X>", [
        ["Ann", "Bea", 0.3, 0.6, 0.2, 0],   # model picks Bea (70%), Elo picks Ann, market picks Bea; Bea won
        ["Cat", "Dee", 0.8, 0.9, None, 1],  # everyone picks Cat, Cat won
        ["Eve", "Fay", 0.5, 0.5, 0.5, 1],  # a tie goes to the first fighter
    ]]]  # fmt: skip
    js = site.TIMEMACHINE_JS.removeprefix("<script>").removesuffix("</script>")
    harness = (
        "const els = {}; const mk = id => els[id] || (els[id] = {id, value: '', innerHTML: '', addEventListener() {}});"
        f"global.document = {{getElementById: mk}}; mk('events').textContent = {json.dumps(json.dumps(events))};"
        "global.history = {replaceState() {}}; global.location = {hash: ''};"
        f"{js}\nconsole.log(JSON.stringify(els.night.innerHTML));"
    )
    out = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=True).stdout
    html = json.loads(out)
    assert "model 3/3, Elo 2/3, market 2/2" in html and "UFC &#60;X&#62;" in html
    first, second, third = re.findall(
        r'class="p">(\w+)</td>.*?data-label="Model">([^<]*)</td>.*?data-label="Elo">([^<]*)</td>.*?data-label="Market">([^<]*)</td>.*?class="w">(\w+)</td>',
        html,
        re.DOTALL,
    )
    assert first == ("Bea", "70%", "40%", "80%", "Bea")
    assert second == ("Cat", "80%", "90%", "–", "Cat")
    assert third == ("Eve", "50%", "50%", "50%", "Eve")
