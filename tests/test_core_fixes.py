"""Public pick regressions. All write paths use temporary directories."""

import json

import pandas as pd
import pytest
from test_live_site import SCOREBOARD, _tables
from test_ufc import _raw

from ufc_analyzer import data, live, site
from ufc_analyzer.backtest import Backtest, walk_forward
from ufc_analyzer.espn import parse_card
from ufc_analyzer.features import build_features

NOW = pd.Timestamp("2030-01-05T20:00Z")


def test_core1_namesakes_have_independent_records_and_elo():
    tables = _tables()
    fights = (
        tables["fights"]
        .iloc[:3]
        .assign(
            date=pd.to_datetime(["2009-01-01", "2010-01-01", "2011-01-01"]),
            fighter_a="Bruno Silva",
            fighter_b=["A", "B", "C"],
            result=1.0,
            weight_class=["Flyweight Bout", "Middleweight Bout", "Flyweight Bout"],
        )
    )
    for rows in (fights, fights.assign(fighter_a="Other Name", fighter_a_id=["11", "22", "11"])):
        x, hist = build_features(rows, tables["fight_stats"], tables["fighters"], 32)
        assert x.ufc_fights_diff.tolist() == [0, 0, 1]
        assert x.elo_logit.iloc[1] == 0 and x.elo_logit.iloc[2] > 0
        assert walk_forward(rows).p_a.iloc[0] == 0.5
        assert len(hist.record) == 5
    lm = live.train_live(dict(tables, fights=fights))
    assert lm.resolve("Bruno Silva", "3895544") != lm.resolve("Bruno Silva", "4333158")
    assert not lm.known(lm.resolve("Bruno Silva", "999"))
    flyweights = live.train_live(dict(tables, fights=fights.iloc[[0, 2]]))
    assert flyweights.resolve("Bruno Silva", "3895544") == "3895544"
    assert not flyweights.known(flyweights.resolve("Bruno Silva", "4333158"))


def test_core1_sparse_ids_survive_csv_loading(tmp_path):
    tables = _tables()
    tables["fights"]["fighter_a_id"] = None
    tables["fights"].loc[0, "fighter_a_id"] = "0011"
    tables["fighters"]["fighter_id"] = None
    tables["fighters"].loc[0, "fighter_id"] = "0011"
    for name, table in tables.items():
        table.to_csv(tmp_path / f"{name}.csv", index=False)
    loaded = data.load_tables(tmp_path)
    assert loaded["fights"].loc[0, "fighter_a_id"] == "0011"
    assert loaded["fighters"].loc[0, "fighter_id"] == "0011"


def test_core2_non_decomposing_letters_match_in_live_and_grading():
    assert live.name_key("Łódź Øø Đđ") == "lodzoodd"
    log = pd.DataFrame([{"fighter_1": "Klaudia Syguła", "fighter_2": "A", "start": NOW, "p_1": 0.6}])
    result = pd.DataFrame(
        [{"fighter_a": "Klaudia Sygula", "fighter_b": "A", "date": NOW.tz_localize(None), "result": 1}]
    )
    assert live.grade(log, result, NOW).status.tolist() == ["won"]


def test_core3_card_closes_at_first_bout_and_picks_have_own_times():
    lm = live.train_live(_tables())
    early = parse_card(SCOREBOARD).assign(ml_1=-150, ml_2=130, start=NOW)
    late = early.assign(fight_id="102", start=NOW + pd.Timedelta(hours=4))
    other = late.assign(event_id="10", event="Other", fight_id="103")
    picks = live.make_picks(pd.concat([early, late, other]), lm, NOW)
    assert picks.fight_id.tolist() == ["103"]
    row = picks.assign(status="pending", rank_from_top=0).iloc[0]
    assert "2030-01-05 20:00:00 UTC" in site.fight_card(row)


def test_core4_only_the_current_pairing_is_live_and_one_result_counts_once(tmp_path):
    tables = _tables()
    lm = live.train_live(tables)
    old = parse_card(SCOREBOARD).assign(ml_1=-150, ml_2=130, fighter_1="Ann", fighter_2="Bea")
    replacement = old.assign(fight_id="102", fighter_2="Cara")
    card = pd.concat([old, replacement, replacement.assign(fight_id="103")], ignore_index=True)
    path = tmp_path / "picks.csv"
    log, _ = live.append_picks(path, live.make_picks(card, lm, NOW))
    before = path.read_bytes()
    result = pd.DataFrame(
        [{"fighter_a": "Ann", "fighter_b": "Cara", "date": NOW.tz_localize(None), "result": 1}]
    )
    graded = live.grade(log, result, NOW + pd.Timedelta(days=1))
    assert graded.result_1.notna().sum() == 1
    assert site.current_card(graded, NOW, replacement).fight_id.tolist() == ["102"]
    assert site.current_card(graded, NOW, old.assign(fighter_2="Dee")).empty
    assert site.current_card(graded, NOW, old.iloc[:0]).empty
    assert path.read_bytes() == before


def test_core5_time_machine_keeps_the_side_of_a_close_pick():
    scored = pd.DataFrame(
        [
            {
                "date": NOW,
                "event": "189",
                "fighter_a": "Mendes",
                "fighter_b": "McGregor",
                "p_model": 0.499531,
                "p_elo": 0.49996,
                "result": 0,
            }
        ]
    )
    html = site.timemachine_page(Backtest(scored, scored.assign(p_market=0.49999), pd.DataFrame(), 32))
    events = json.loads(html.split('id="events">')[1].split("</script>")[0])
    assert all(p < 0.5 for p in events[0][2][0][2:5])


def test_core6_rejects_empty_stats_and_shrinking_tables_before_replacement(tmp_path, monkeypatch):
    results, events = _raw()
    stats = pd.DataFrame(
        [["UFC 1", "Amy A vs. Bob B", "Amy A", 0, "7 of 13", "0 of 0", 0, "0:00"]],
        columns=["EVENT", "BOUT", "FIGHTER", "KD", "SIG.STR.", "TD", "SUB.ATT", "CTRL"],
    )
    profiles = pd.DataFrame(
        [["Amy A", "--", "--", "", "--"]], columns=["FIGHTER", "HEIGHT", "REACH", "STANCE", "DOB"]
    )
    sources = {
        data.RESULTS_URL: results,
        data.EVENTS_URL: events,
        data.STATS_URL: stats.iloc[:0],
        data.FIGHTERS_URL: profiles,
    }
    monkeypatch.setattr(data, "download_csv", sources.__getitem__)
    monkeypatch.setattr(
        data,
        "download",
        lambda url: (
            b"""@ATTRIBUTE date DATE
@ATTRIBUTE R_fighter STRING
@ATTRIBUTE B_fighter STRING
@ATTRIBUTE R_odds NUMERIC
@ATTRIBUTE B_odds NUMERIC
@ATTRIBUTE Winner STRING
@DATA
01/01/2012,A,B,-110,110,Red"""
        ),
    )
    with pytest.raises(ValueError, match="fight_stats"):
        data.fetch_all(tmp_path)
    assert not list(tmp_path.iterdir())
    sources[data.STATS_URL] = stats
    (tmp_path / "fighters.csv").write_text("name\nA\nB\n")
    with pytest.raises(ValueError, match="fighters"):
        data.fetch_all(tmp_path)
    assert [p.read_text() for p in tmp_path.iterdir()] == ["name\nA\nB\n"]


def test_gpt8_7_figure_has_one_static_focusable_name():
    html = site.picture("scoreboard", "Accuracy")
    assert html.count("Accuracy") == 1 and html.count('alt=""') == 2
    assert 'tabindex="0"' in html.split(">")[0]
