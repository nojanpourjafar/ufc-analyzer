import re
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pandas as pd
import pytest
from test_live_site import SCOREBOARD, _tables

from ufc_analyzer import live
from ufc_analyzer.espn import parse_card
from ufc_analyzer.live import append_picks, make_picks, read_log, train_live

NOW = pd.Timestamp("2030-01-05T14:00:00-05:00")
CARD = parse_card(SCOREBOARD).assign(ml_1=float("nan"), ml_2=float("nan"))
VERSION = ["model_version", "train_cutoff", "inputs_sha", "logged_at"]


def test_versioned_pick_after_legacy_row(tmp_path):
    tables = _tables()
    lm = train_live(tables)
    picks = make_picks(CARD, lm, NOW)
    path = tmp_path / "picks.csv"
    legacy = picks.loc[:, :"predicted_at"].assign(fight_id="001")
    legacy.to_csv(path, index=False, lineterminator="\r\n")
    old_row = path.read_bytes().split(b"\n", 1)[1]
    log, added = append_picks(path, picks)
    assert added == 1 and log.fight_id.tolist() == ["001", "101"]
    assert path.read_bytes().split(b"\n", 1)[1].startswith(old_row)
    assert log.loc[0, VERSION].isna().all()
    row = log.iloc[1]
    assert row.model_version
    assert row.train_cutoff == tables["fights"].date.max().date().isoformat()
    assert row.logged_at == row.predicted_at == "2030-01-05T19:00:00Z"
    assert re.fullmatch("[0-9a-f]{64}", row.inputs_sha)
    later = make_picks(CARD.assign(ml_1=-150, ml_2=130), lm, NOW + pd.Timedelta(hours=1))
    assert later.iloc[0].inputs_sha == row.inputs_sha
    changed = make_picks(CARD.assign(fighter_2="Replacement", id_2="999"), lm, NOW)
    assert changed.iloc[0].inputs_sha != row.inputs_sha
    assert read_log(path).equals(log)


def test_first_later_line_follows_original_fighter_order(tmp_path):
    lm = train_live(_tables())
    path = tmp_path / "picks.csv"
    card = CARD.assign(fighter_1="Ann", fighter_2="Bea")
    first = make_picks(card, lm, NOW)
    append_picks(path, first)
    original = path.read_bytes()
    reversed_card = card.assign(fighter_1="Bea", fighter_2="Ann", id_1="2", id_2="1", ml_1=130, ml_2=-150)
    later = make_picks(reversed_card, lm, NOW + pd.Timedelta(hours=1))
    log, added = append_picks(path, later)
    assert added == 0 and len(log) == 1
    assert path.read_bytes() == original
    assert log[["ml_1", "ml_2", "p_market_1"]].isna().all().all()
    row = log.iloc[0]
    assert (row.later_ml_1, row.later_ml_2) == (-150, 130)
    assert row.later_p_market_1 == pytest.approx(69 / 119)
    assert row.later_logged_at == "2030-01-05T20:00:00Z"
    assert row.logged_at == "2030-01-05T19:00:00Z"
    append_picks(path, make_picks(card.assign(ml_1=-110, ml_2=-110), lm, NOW + pd.Timedelta(hours=2)))
    assert read_log(path).equals(log)


def test_torn_later_line_can_be_retried_for_a_legacy_pick(tmp_path):
    lm = train_live(_tables())
    path = tmp_path / "picks.csv"
    make_picks(CARD, lm, NOW).loc[:, :"predicted_at"].to_csv(path, index=False)
    original = path.read_bytes()
    later = make_picks(CARD.assign(ml_1=-150, ml_2=130), lm, NOW + pd.Timedelta(hours=1))
    append_picks(path, later)
    lines = path.with_suffix(".lines.csv")
    lines.write_bytes(lines.read_bytes()[:-6])
    log, added = append_picks(path, later)
    assert added == 0 and path.read_bytes() == original
    assert log.loc[0, VERSION].isna().all()
    assert log.later_logged_at.tolist() == ["2030-01-05T20:00:00Z"]


def test_fallback_tracks_changes_outside_model(monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(live, "version", lambda _: "0.1.0")
    original = live._model_version()
    read = Path.read_bytes

    def changed(path):
        return read(path) + (b"# changed shrinkage" if path.name == "features.py" else b"")

    monkeypatch.setattr(Path, "read_bytes", changed)
    assert live._model_version() != original


def test_fallback_without_installed_metadata(monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(live, "version", missing)
    assert re.fullmatch(r"unknown\+[0-9a-f]{64}", live._model_version())
