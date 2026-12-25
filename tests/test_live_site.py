"""Offline tests for the live layer (ESPN parsing, the append-only pick log, grading) and the site build."""

import json

import numpy as np
import pandas as pd
import pytest
from test_features_model_market import _sim

from ufc_analyzer import site
from ufc_analyzer.backtest import run_backtest
from ufc_analyzer.espn import parse_card, parse_moneylines
from ufc_analyzer.live import LOG_COLUMNS, append_picks, grade, make_picks, train_live

SCOREBOARD = {
    "events": [
        {
            "id": "9",
            "name": "UFC 999: A vs. B",
            "date": "2030-01-05T22:00Z",
            "competitions": [
                {
                    "id": "101",
                    "date": "2030-01-05T23:00Z",
                    "type": {"abbreviation": "Flyweight"},
                    "status": {"type": {"state": "pre"}},
                    "competitors": [
                        {"id": "2", "order": 2, "athlete": {"displayName": "F001"}},
                        {"id": "1", "order": 1, "athlete": {"displayName": "F000"}},
                    ],
                },
            ],
        },
        {
            "id": "10",
            "name": "UFC 1000: Incomplete",
            "date": "2030-01-05T22:00Z",
            "competitions": [
                {"id": "102", "competitors": [{"id": "3", "order": 1, "athlete": {"displayName": "Solo"}}]},
            ],
        },
    ]
}


def test_parse_card_orders_fighters_and_skips_broken_bouts():
    card = parse_card(SCOREBOARD)
    assert len(card) == 1
    r = card.iloc[0]
    assert (r.fighter_1, r.fighter_2, r.id_1, r.id_2, r.state) == ("F000", "F001", "1", "2", "pre")
    assert r.start == pd.Timestamp("2030-01-05T23:00Z")


def test_parse_moneylines_maps_athlete_ids():
    odds = {
        "items": [
            {
                "homeAthleteOdds": {"moneyLine": -150, "athlete": {"$ref": "http://x/athletes/1?lang=en"}},
                "awayAthleteOdds": {"moneyLine": 130, "athlete": {"$ref": "http://x/athletes/2?lang=en"}},
            }
        ]
    }
    assert parse_moneylines(odds) == {"1": -150.0, "2": 130.0}
    assert parse_moneylines({"items": []}) == {}


def _tables():
    fights, stats, profiles = _sim(years=6)
    fights = fights.assign(weight_class="Flyweight Bout")
    late = fights[fights["date"].dt.year >= 2008].iloc[::3]
    odds = pd.DataFrame(
        {
            "date": late["date"],
            "red": late["fighter_a"],
            "blue": late["fighter_b"],
            "red_odds": -130.0,
            "blue_odds": 110.0,
        }
    )
    return {"fights": fights, "fight_stats": stats, "fighters": profiles, "odds": odds}


def test_live_and_backtest_freeze_feature_k_before_the_first_test_year():
    tables = _tables()
    tables["fights"] = (
        tables["fights"]
        .iloc[:3]
        .assign(
            date=pd.to_datetime(["2009-12-31", "2010-01-01", "2011-01-01"]),
            fighter_a="A",
            fighter_b="B",
            result=1.0,
        )
    )
    # One prior bout ties the grid. Only after the rematch is a large K rewarded.
    lm = train_live(tables)
    assert lm.k == run_backtest(tables).k_features == 16
    assert train_live(tables, first_year=2011).k == run_backtest(tables, first_year=2011).k_features == 96
    with pytest.raises(ValueError, match="after the last training date"):
        lm.matchup("A", "B", pd.Timestamp("2011-01-01 23:00"))


def test_picks_skip_started_fights_and_the_log_never_rewrites(tmp_path):
    tables = _tables()
    lm = train_live(tables)
    card = parse_card(SCOREBOARD).assign(ml_1=-150.0, ml_2=130.0)
    now = pd.Timestamp("2030-01-05T20:00Z")
    picks = make_picks(card, lm, now)
    assert len(picks) == 1 and list(picks.columns) == LOG_COLUMNS
    assert 0 < picks.iloc[0].p_1 < 1 and 0.5 < picks.iloc[0].p_market_1 < 0.6
    assert make_picks(card, lm, pd.Timestamp("2030-01-05T22:58Z")).empty  # starts within 5 minutes

    path = tmp_path / "picks.csv"
    _, added = append_picks(path, picks)
    assert added == 1
    log2, added2 = append_picks(path, picks.assign(p_1=0.99))  # same fight again: ignored, not rewritten
    assert added2 == 0 and log2.iloc[0].p_1 == picks.iloc[0].p_1
    swapped = picks.assign(fighter_2="Replacement")  # late replacement on the same ESPN fight id
    assert append_picks(path, swapped)[1] == 1


def test_grade_matches_either_order_and_marks_unmatched():
    start = pd.Timestamp("2030-01-05T23:00Z")
    log = pd.DataFrame(
        {
            "fighter_1": ["Amy A", "Cal C", "Eve E"],
            "fighter_2": ["Bob B", "Dan D", "Fay F"],
            "p_1": [0.7, 0.6, 0.5],
            "start": [start] * 3,
        }
    )
    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2030-01-05", "2030-01-06"]),
            "fighter_a": ["Amy A", "Cal C"],
            "fighter_b": ["Bob B", "Dan D"],
            "result": [0.0, 1.0],
        }
    )
    swapped = log.assign(fighter_1=["Bob B", "Cal C", "Eve E"], fighter_2=["Amy A", "Dan D", "Fay F"])
    assert grade(swapped, fights, start)["status"].tolist() == [
        "won",
        "pending",
        "pending",
    ]  # Jan 6 is a day off
    g = grade(swapped, fights, start + pd.Timedelta(days=3))
    assert g["result_1"].tolist()[:2] == [1.0, 1.0]  # Bob beat Amy; Cal beat Dan
    assert g["status"].tolist() == ["won", "won", "no result"]
    later = grade(log, fights, start + pd.Timedelta(days=4))
    assert later["status"].tolist() == ["lost", "won", "no result"]


def test_site_builds_every_page(tmp_path):
    tables = _tables()
    bt = run_backtest(tables, first_year=2008)
    lm = train_live(tables)
    card = parse_card(SCOREBOARD).assign(ml_1=np.nan, ml_2=np.nan)
    now = pd.Timestamp("2030-01-05T20:00Z")
    log = grade(make_picks(card, lm, now), tables["fights"], now)
    written = site.build(tmp_path, tables, bt, lm, log, now)
    names = {p.name for p in written}
    assert {
        "index.html",
        "record.html",
        "rankings.html",
        "matchup.html",
        "timemachine.html",
        "about.html",
    } <= names
    index = (tmp_path / "index.html").read_text()
    assert "UFC 999: A vs. B" in index and "F000" in index
    assert "No line at prediction time" in index and "when ESPN posts one" not in index
    assert "2030-01-05 20:00:00 UTC" in index
    assert json.loads((tmp_path / "api" / "next.json").read_text())["fights"][0]["status"] == "pending"
    # the matchup tool's embedded model must parse as JSON
    html = (tmp_path / "matchup.html").read_text()
    blob = html.split('id="model-data">')[1].split("</script>")[0]
    assert len(json.loads(blob)["coef"]) == len(json.loads(blob)["features"])


def test_case_study_discloses_profile_sensitivity():
    html = site.about_page(run_backtest(_tables(), first_year=2008))
    assert "nothing from the future leaks in" not in html
    assert "current profiles" in html and "chose features after" in html
    assert "without profiles" in html and "0.64754" in html and "0.65816" in html
    assert "7,632" in html and "MODEL_CARD.md" in html


def test_record_keeps_version_and_time_per_pick():
    tables = _tables()
    now = pd.Timestamp("2030-01-05T20:00Z")
    card = parse_card(SCOREBOARD).assign(ml_1=np.nan, ml_2=np.nan)
    old = make_picks(card, train_live(tables), now).assign(
        status="no result", model_version=np.nan, logged_at=np.nan
    )
    new = old.assign(model_version="v2", logged_at="2030-01-05T20:01:02+00:00")
    html = site.record_page(pd.concat([old, new]), run_backtest(tables, first_year=2008))
    assert "legacy forecast" in html and "2030-01-05 20:00:00 UTC" in html
    assert "v2" in html and "2030-01-05 20:01:02 UTC" in html
    assert html.count("No line at prediction time") == 2
