import json
import sys

import pandas as pd
from test_live_site import SCOREBOARD, _tables

from scripts import ufc_live
from ufc_analyzer.espn import parse_card
from ufc_analyzer.live import read_log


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
