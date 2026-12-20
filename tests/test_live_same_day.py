import json
import sys

import pandas as pd
import pytest
from test_live_site import SCOREBOARD, _tables

from scripts import ufc_live
from ufc_analyzer.espn import parse_card
from ufc_analyzer.live import grade, read_log


@pytest.mark.parametrize(
    "dates, expected",
    [([], "pending"), (["2030-01-04"], "pending"), (["2030-01-05"], "no result")],
)
def test_grade_unmatched_waits_for_new_york_bout_day_on_stale_snapshot(dates, expected):
    start = pd.Timestamp("2030-01-06T03:00Z")  # Jan 5 in New York
    log = parse_card(SCOREBOARD).assign(start=start, p_1=0.7)
    fights = pd.DataFrame({"date": pd.to_datetime(dates)}).assign(fighter_a="X", fighter_b="Y", result=1.0)

    graded = grade(log, fights, start + pd.Timedelta(days=4))

    assert graded["status"].tolist() == [expected]
    assert graded["result_1"].isna().all()


@pytest.mark.parametrize("result, status", [(1.0, "won"), (0.0, "lost"), (0.5, "draw")])
def test_grade_preserves_settled_picks_on_stale_snapshot(result, status):
    log = parse_card(SCOREBOARD).assign(p_1=0.7)
    now = log["start"].iloc[0] + pd.Timedelta(days=4)
    fights = pd.DataFrame(
        [{"date": pd.Timestamp("2030-01-05"), "fighter_a": "F000", "fighter_b": "F001", "result": result}]
    )
    graded = grade(log, fights, now)
    stale = fights.assign(date=pd.Timestamp("2029-12-29"), fighter_a="X", fighter_b="Y")

    regraded = grade(graded, stale, now)

    assert regraded["status"].tolist() == [status]
    assert regraded["result_1"].tolist() == [result]


def test_rebuild_skips_same_day_bout_and_grades_remaining_picks(tmp_path, monkeypatch, capsys):
    tables = _tables()
    for name in ("fights", "odds"):
        tables[name]["date"] += pd.DateOffset(years=1)
    cutoff = tables["fights"]["date"].max()
    same_day_start = cutoff.tz_localize("America/New_York") + pd.Timedelta(hours=23)
    now = same_day_start.tz_convert("UTC") - pd.Timedelta(hours=1)
    same_day = parse_card(SCOREBOARD).assign(start=same_day_start.tz_convert("UTC"), ml_1=-150.0, ml_2=130.0)
    later = same_day.assign(
        fight_id="103",
        fighter_1="Later Red",
        fighter_2="Later Blue",
        start=same_day["start"] + pd.Timedelta(days=1),
    )
    card = pd.concat([same_day, later], ignore_index=True)
    log, site = tmp_path / "picks.csv", tmp_path / "site"
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz: now)
    monkeypatch.setattr(ufc_live, "load_tables", lambda _: tables)
    monkeypatch.setattr(ufc_live, "fetch_card", lambda: card)
    monkeypatch.setattr(sys, "argv", ["ufc_live.py", "--no-fetch", "--log", str(log), "--site", str(site)])

    ufc_live.main()

    assert read_log(log)["fight_id"].tolist() == ["103"]
    assert (site / "index.html").is_file()
    output = capsys.readouterr().out
    assert [line for line in output.splitlines() if line.startswith("Skipping ")] == [
        "Skipping F000 vs. F001: bout date is on or before the training cutoff."
    ]
    assert json.loads((site / "api" / "next.json").read_text())["fights"][0]["status"] == "pending"


def test_live_job_keeps_win_when_next_download_is_stale(tmp_path, monkeypatch, capsys):
    tables = _tables()
    for name in ("fights", "odds"):
        tables[name]["date"] += pd.DateOffset(years=1)
    tables["fights"].loc[tables["fights"].index[-1], "date"] += pd.Timedelta(days=7)
    last = tables["fights"].iloc[-1]
    log, site = tmp_path / "picks.csv", tmp_path / "site"
    pick = parse_card(SCOREBOARD).assign(
        start=last.date.tz_localize("UTC") + pd.Timedelta(hours=23),
        fighter_1=last.fighter_a,
        fighter_2=last.fighter_b,
        predicted_at="2010-01-01T00:00:00Z",
        known_1=True,
        known_2=True,
        p_1=0.7 if last.result else 0.3,
        p_elo_1=0.5,
    )
    pick.reindex(columns=ufc_live.LOG_COLUMNS).to_csv(log, index=False)
    original = log.read_bytes()
    monkeypatch.setattr(ufc_live, "load_tables", lambda _: tables)
    monkeypatch.setattr(ufc_live, "fetch_card", lambda: None)
    monkeypatch.setattr(sys, "argv", ["ufc_live.py", "--no-fetch", "--log", str(log), "--site", str(site)])

    ufc_live.main()
    assert "{'won': 1}" in capsys.readouterr().out
    tables["fights"] = tables["fights"].loc[tables["fights"].date < last.date]
    ufc_live.main()
    assert "{'won': 1}" in capsys.readouterr().out
    assert log.read_bytes() == original
