"""Boundary tests for data loading, Elo bookkeeping, the model fit path and the download script.

Each test pins a value or an ordering that a one-token slip in the source would otherwise move
without any other test noticing.
"""

import http.client
import importlib.util
import os
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer import data
from ufc_analyzer.data import (
    fight_minutes,
    load_tables,
    parse_odds_arff,
    to_fight_stats,
    to_fighters,
    to_fights,
)
from ufc_analyzer.elo import EloModel, run_elo
from ufc_analyzer.features import FEATURES, FighterHistory, build_features, keyed_fights
from ufc_analyzer.model import PREFIGHT_L2, LogisticModel, fit, predict, walk_forward_model

ROOT = Path(__file__).resolve().parents[1]
DAY = pd.Timestamp("2024-01-01")
NO_PROFILES = pd.DataFrame(columns=["name", "height_in", "reach_in", "dob"])


# --- Elo ------------------------------------------------------------------------------------------


def test_elo_update_moves_exactly_k_over_two_for_an_even_match_and_k_is_honoured():
    for k, win in ((32.0, 16.0), (10.0, 5.0), (0.0, 0.0)):
        m = EloModel(k=k)
        m.update("A", "B", 1.0)
        assert m.rating("A") == pytest.approx(1500 + win)
        assert m.rating("B") == pytest.approx(1500 - win)
    m = EloModel()
    m.update("A", "B", 0.0)
    assert m.rating("A") == pytest.approx(1484)
    assert m.rating("B") == pytest.approx(1516)


def test_elo_win_prob_follows_the_400_point_scale_and_the_mean_is_the_default():
    m = EloModel(ratings={"A": 1900.0, "B": 1500.0})
    assert m.win_prob("A", "B") == pytest.approx(10 / 11)
    assert m.win_prob("B", "A") == pytest.approx(1 / 11)
    assert EloModel(mean=1200.0).rating("new") == 1200.0
    assert EloModel(mean=1200.0).win_prob("x", "y") == 0.5


def test_a_draw_costs_the_favourite_and_pays_the_underdog():
    m = EloModel(ratings={"A": 1900.0, "B": 1500.0})
    m.update("A", "B", 0.5)
    shift = 32 * (0.5 - 10 / 11)
    assert m.rating("A") == pytest.approx(1900 + shift)
    assert m.rating("B") == pytest.approx(1500 - shift)
    assert m.rating("A") < 1900 and m.rating("B") > 1500


def test_an_upset_moves_the_ratings_further_than_an_expected_win():
    expected, upset = (EloModel(ratings={"A": 1700.0, "B": 1500.0}) for _ in range(2))
    expected.update("A", "B", 1.0)
    upset.update("A", "B", 0.0)
    assert 1700 - upset.rating("A") > expected.rating("A") - 1700 > 0


def _elo_fights(dates, a, b, result):
    return pd.DataFrame({"date": pd.to_datetime(dates), "fighter_a": a, "fighter_b": b, "result": result})


def test_run_elo_returns_preupdate_probabilities_in_order_and_passes_k_through():
    fights = _elo_fights(["2020-01-01", "2020-02-01", "2020-03-01"], ["A"] * 3, ["B"] * 3, [1.0, 1.0, 0.5])
    probs, model = run_elo(fights, k=20)
    r1 = 1500 + 10
    p2 = 1 / (1 + 10 ** (-(2 * 10) / 400))
    r2 = r1 + 20 * (1 - p2) / 1
    p3 = 1 / (1 + 10 ** (-(2 * (r2 - 1500)) / 400))
    assert probs[0] == 0.5
    assert probs[1] == pytest.approx(p2)
    assert probs[2] == pytest.approx(p3)
    assert model.k == 20
    assert model.rating("A") == pytest.approx(r2 + 20 * (0.5 - p3))
    assert model.rating("A") + model.rating("B") == pytest.approx(3000)


def test_run_elo_scores_a_same_day_card_before_updating_and_updates_in_card_order():
    day = "2020-01-01"
    fights = _elo_fights([day, day, "2020-01-02"], ["A", "A", "A"], ["B", "C", "B"], [1.0, 1.0, 1.0])
    probs, model = run_elo(fights)
    assert probs[0] == probs[1] == 0.5
    assert probs[2] > 0.5
    assert model.rating("B") < 1500 and model.rating("C") < 1500


def test_run_elo_handles_empty_and_single_fight_tables():
    empty = _elo_fights([], [], [], [])
    probs, model = run_elo(empty)
    assert len(probs) == 0 and model.ratings == {}
    probs, _ = run_elo(_elo_fights(["2020-01-01"], ["A"], ["B"], [1.0]))
    assert probs.tolist() == [0.5]


def test_run_elo_refuses_a_table_one_row_out_of_order():
    fights = _elo_fights(["2020-01-02", "2020-01-01"], ["A", "A"], ["B", "C"], [1.0, 1.0])
    with pytest.raises(ValueError, match="sorted"):
        run_elo(fights)


# --- fight_minutes --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rnd", "time", "fmt", "expected"),
    [
        (1, "2:30", "3 Rnd (5-5-5)", 2.5),
        (3, "2:30", "3 Rnd (5-5-5)", 12.5),
        (5, "5:00", "5 Rnd (5-5-5-5-5)", 25.0),
        (2, "1:30", "1 Rnd + OT (12-3)", 13.5),
        (3, "0:30", "3 Rnd (3-3-3)", 6.5),
        (3, "1:00", "No Time Limit", 11.0),
        (2, "1:00", None, 6.0),
        (4, "0:15", "3 Rnd (5-5-5)", 15.25),
    ],
)
def test_fight_minutes_adds_the_full_earlier_rounds_to_the_clock(rnd, time, fmt, expected):
    assert fight_minutes(rnd, time, fmt) == pytest.approx(expected)


@pytest.mark.parametrize(("rnd", "time"), [(np.nan, "1:00"), (1, "--"), (1, None), (1, 100)])
def test_fight_minutes_is_nan_when_the_round_or_clock_is_unusable(rnd, time):
    assert np.isnan(fight_minutes(rnd, time, "3 Rnd (5-5-5)"))


# --- to_fights ------------------------------------------------------------------------------------


def _raw(rows, events):
    results = pd.DataFrame(
        {
            "EVENT": [r[0] for r in rows],
            "BOUT": [r[1] for r in rows],
            "OUTCOME": [r[2] for r in rows],
            "WEIGHTCLASS": ["Open"] * len(rows),
            "METHOD": ["Decision"] * len(rows),
            "ROUND": [3] * len(rows),
            "TIME": ["5:00"] * len(rows),
            "TIME FORMAT": ["3 Rnd (5-5-5)"] * len(rows),
        }
    )
    return results, pd.DataFrame({"EVENT": list(events), "DATE": list(events.values())})


def test_to_fights_turns_the_source_order_into_alphabetical_with_the_result_following():
    rows = [
        ("E", "Ann vs. Bo", "W/L"),  # a=Ann, Ann won
        ("E", "Bo vs. Ann", "W/L"),  # swapped: Ann is a, Bo (b) won -> 0
        ("E", "Ann vs. Bo", "D/D"),
        ("E", "Bo vs. Ann", "D/D"),  # a draw is still a draw after the flip
        ("E", "Bo vs. Ann", "L/W"),  # Ann won
    ]
    fights, _ = to_fights(*_raw(rows, {"E": "May 05, 2020"}))
    assert fights["fighter_a"].tolist() == ["Ann"] * 5
    assert fights["fighter_b"].tolist() == ["Bo"] * 5
    assert fights["result"].tolist() == [1.0, 0.0, 0.5, 0.5, 1.0]
    assert fights["bout"].tolist() == [r[1] for r in rows]


def test_to_fights_leaves_a_bout_between_two_identical_names_as_written():
    fights, _ = to_fights(*_raw([("E", "Twin vs. Twin", "W/L")], {"E": "May 05, 2020"}))
    assert fights["result"].tolist() == [1.0]


def test_to_fights_sorts_by_date_keeps_card_order_and_resets_the_index():
    rows = [
        ("Late", "A vs. B", "W/L"),
        ("Early", "C vs. D", "W/L"),
        ("Late", "E vs. F", "W/L"),
        ("Early", "G vs. H", "W/L"),
    ]
    events = {"Late": "June 01, 2021", "Early": "January 09, 2019"}
    fights, _ = to_fights(*_raw(rows, events))
    assert fights["fighter_a"].tolist() == ["C", "G", "A", "E"]
    assert fights["date"].tolist() == [pd.Timestamp("2019-01-09")] * 2 + [pd.Timestamp("2021-06-01")] * 2
    assert fights.index.tolist() == [0, 1, 2, 3]
    assert list(fights.columns) == data.COLUMNS


def test_to_fights_counts_unmatched_events_and_drops_them_with_no_contests():
    rows = [
        ("E", "A vs. B", "W/L"),
        ("Ghost", "C vs. D", "W/L"),
        ("E", "G vs. H", "NC/NC"),
        ("Ghost", "I vs. J", "NC/NC"),
    ]
    fights, unmatched = to_fights(*_raw(rows, {"E": "May 05, 2020"}))
    assert unmatched == 2  # both Ghost rows have no date, whatever their outcome
    assert fights["fighter_a"].tolist() == ["A"]


def test_to_fights_keeps_every_result_row_when_the_events_table_is_shorter():
    rows = [("E", "A vs. B", "W/L"), ("F", "C vs. D", "W/L")]
    fights, unmatched = to_fights(*_raw(rows, {"E": "May 05, 2020"}))
    assert (len(fights), unmatched) == (1, 1)


def test_to_fights_strips_names_and_carries_round_minutes_and_method():
    results, events = _raw([(" E ", " Zed vs. Amy ", " W/L ")], {"E": "May 05, 2020"})
    results.loc[0, ["METHOD", "WEIGHTCLASS", "TIME"]] = [" KO/TKO ", " Heavy ", " 1:30 "]
    results.loc[0, "ROUND"] = 2
    fights, _ = to_fights(results, events)
    row = fights.iloc[0]
    assert (row["fighter_a"], row["fighter_b"], row["result"]) == ("Amy", "Zed", 0.0)
    assert (row["method"], row["weight_class"], row["round"]) == ("KO/TKO", "Heavy", 2)
    assert row["minutes"] == pytest.approx(6.5)


def test_to_fights_rejects_a_bout_it_cannot_split():
    with pytest.raises(ValueError, match="cannot split"):
        to_fights(*_raw([("E", "A vs. B vs. C", "W/L")], {"E": "May 05, 2020"}))
    with pytest.raises(ValueError, match="cannot split"):
        to_fights(*_raw([("E", "Solo", "W/L")], {"E": "May 05, 2020"}))


def test_to_fights_with_a_repeated_event_name_does_not_duplicate_fights():
    rows = [("E", "A vs. B", "W/L")]
    results, events = _raw(rows, {"E": "May 05, 2020"})
    events = pd.concat([events, events], ignore_index=True)
    fights, _ = to_fights(results, events)
    assert len(fights) == 1
    events.loc[1, "DATE"] = "June 06, 2020"
    with pytest.raises(ValueError, match="different dates"):
        to_fights(results, events)


# --- fight stats and fighters ---------------------------------------------------------------------


def test_fight_stats_sum_rounds_and_keep_unknowns_unknown():
    rows = [
        ("E", "A vs. B", "A", "1", "5 of 10", "1 of 2", "1", "1:30"),
        ("E", "A vs. B", "A", "0", "7 of 12", "0 of 1", "2", "0:45"),
        ("E", "A vs. B", "B", "0", "3 of 9", "0 of 0", "0", "--"),
        ("E", "A vs. B", None, "0", "1 of 1", "0 of 0", "0", "--"),
    ]
    stats = pd.DataFrame(
        rows, columns=["EVENT", "BOUT", "FIGHTER", "KD", "SIG.STR.", "TD", "SUB.ATT", "CTRL"]
    )
    out = to_fight_stats(stats).set_index("fighter")
    assert out.index.tolist() == ["A", "B"]
    a, b = out.loc["A"], out.loc["B"]
    assert (a["kd"], a["sig_landed"], a["sig_attempted"]) == (1, 12, 22)
    assert (a["td_landed"], a["td_attempted"], a["sub_att"], a["ctrl_sec"]) == (1, 3, 3, 135)
    assert (b["sig_landed"], b["sig_attempted"], b["td_attempted"]) == (3, 9, 0)
    assert np.isnan(b["ctrl_sec"])  # never "0:00": control time was not recorded


def test_fighters_parse_inches_and_stance_and_drop_namesakes():
    tott = pd.DataFrame(
        {
            "FIGHTER": [" Ann ", "Twin", "Twin", "Bo", "Cy"],
            "HEIGHT": ["5' 11\"", "6' 0\"", "6' 1\"", "--", "5' 0\""],
            "REACH": ['72"', '70"', '71"', "--", '60.5"'],
            "STANCE": ["Orthodox", "Southpaw", "Orthodox", "", "nan"],
            "DOB": ["Jan 05, 1990", "Feb 01, 1991", "Feb 02, 1991", "--", "Dec 31, 1980"],
        }
    )
    out = to_fighters(tott).set_index("name")
    assert out.index.tolist() == ["Ann", "Bo", "Cy"]
    assert out.loc["Ann", ["height_in", "reach_in"]].tolist() == [71, 72]
    assert out.loc["Ann", "dob"] == pd.Timestamp("1990-01-05")
    assert out.loc["Cy", ["height_in", "reach_in"]].tolist() == [60, 60.5]
    assert out.loc["Bo", ["height_in", "reach_in"]].isna().all() and pd.isna(out.loc["Bo", "dob"])
    assert out["stance"].tolist()[0] == "Orthodox"
    assert out["stance"].iloc[1:].isna().all()


# --- odds and loading -----------------------------------------------------------------------------

ARFF = """@RELATION odds
@ATTRIBUTE date STRING
@ATTRIBUTE R_fighter STRING
@ATTRIBUTE B_fighter STRING
@ATTRIBUTE R_odds NUMERIC
@ATTRIBUTE B_odds NUMERIC
@ATTRIBUTE Winner STRING
@DATA
% a comment
03/21/2015,'Ann A','Bo B',-150,130,Red

04/04/2016,'O\\'Neil','Cy C',?,120,Blue
06/06/2018,'Fy F','Gus G',150,?,Red
07/07/2019,'Hy H','Ivy I',110,-130,?
05/05/2017,'Di D','Ed E',200,-250,Blue
"""


def test_odds_parse_keeps_quoted_names_and_drops_rows_missing_either_line():
    out = parse_odds_arff(ARFF)
    assert out["red"].tolist() == ["Ann A", "Hy H", "Di D"]
    assert out["blue"].tolist() == ["Bo B", "Ivy I", "Ed E"]
    assert out["red_odds"].tolist() == [-150, 110, 200]
    assert out["blue_odds"].tolist() == [130, -130, -250]
    assert out["winner"].isna().tolist() == [False, True, False]
    assert out["winner"].tolist()[0] == "Red" and out["winner"].tolist()[2] == "Blue"
    assert out["date"].dt.year.tolist() == [2015, 2019, 2017]
    assert out.index.tolist() == [0, 1, 2]


def test_load_tables_names_every_missing_file_and_types_ids_as_text(tmp_path):
    (tmp_path / "fights.csv").write_text("date\n2020-01-01\n")
    with pytest.raises(FileNotFoundError, match="^missing fight_stats, fighters, odds in ") as err:
        load_tables(str(tmp_path))
    assert "fight_stats, fighters, odds" in str(err.value) and "fights," not in str(err.value)
    (tmp_path / "fights.csv").write_text("date,fighter_a_id,fighter_b_id\n2020-01-01,007,010\n")
    (tmp_path / "fight_stats.csv").write_text("event\nE\n")
    (tmp_path / "fighters.csv").write_text("fighter_id,dob\n0042,1990-01-01\n")
    (tmp_path / "odds.csv").write_text("date\n2020-01-01\n")
    t = load_tables(str(tmp_path))
    assert t["fights"].loc[0, ["fighter_a_id", "fighter_b_id"]].tolist() == ["007", "010"]
    assert t["fighters"].loc[0, "fighter_id"] == "0042"
    assert t["fights"]["date"].dtype.kind == "M" and t["fighters"]["dob"].dtype.kind == "M"
    assert t["odds"]["date"].dtype.kind == "M"


# --- fetch_all ------------------------------------------------------------------------------------


def _upstream(n=2):
    results = pd.DataFrame(
        {
            "EVENT": ["E"] * n + ["E"],
            "BOUT": [f"A{i} vs. B{i}" for i in range(n)] + ["X vs. Y"],
            "OUTCOME": ["W/L"] * n + ["NC/NC"],
            "WEIGHTCLASS": ["Open"] * (n + 1),
            "METHOD": ["KO/TKO"] * (n + 1),
            "ROUND": [1] * (n + 1),
            "TIME": ["1:00"] * (n + 1),
            "TIME FORMAT": ["3 Rnd (5-5-5)"] * (n + 1),
        }
    )
    events = pd.DataFrame({"EVENT": ["E"], "DATE": ["May 05, 2020"]})
    stats = pd.DataFrame(
        {
            "EVENT": ["E", "E"],
            "BOUT": ["A0 vs. B0"] * 2,
            "FIGHTER": ["A0", "B0"],
            "KD": ["0", "0"],
            "SIG.STR.": ["1 of 2", "0 of 1"],
            "TD": ["0 of 0"] * 2,
            "SUB.ATT": ["0", "0"],
            "CTRL": ["--", "--"],
        }
    )
    tott = pd.DataFrame(
        {
            "FIGHTER": ["A0"],
            "HEIGHT": ["5' 10\""],
            "REACH": ['70"'],
            "STANCE": ["Orthodox"],
            "DOB": ["Jan 01, 1990"],
        }
    )
    return {"results": results, "events": events, "stats": stats, "tott": tott}


def _patch_net(monkeypatch, up, odds=ARFF):
    by_url = {
        data.RESULTS_URL: up["results"],
        data.EVENTS_URL: up["events"],
        data.STATS_URL: up["stats"],
        data.FIGHTERS_URL: up["tott"],
    }
    monkeypatch.setattr(data, "download_csv", lambda url: by_url[url].copy())
    monkeypatch.setattr(data, "download", lambda url, timeout=120: odds.encode())


def _csv_rows(path):
    with path.open() as f:
        return sum(1 for _ in f) - 1


def test_fetch_all_writes_four_tables_and_reports_what_it_dropped(tmp_path, monkeypatch):
    _patch_net(monkeypatch, _upstream())
    got = data.fetch_all(str(tmp_path / "new"))
    out = tmp_path / "new"
    assert sorted(p.name for p in out.iterdir()) == [
        "fight_stats.csv",
        "fighters.csv",
        "fights.csv",
        "odds.csv",
    ]
    assert (got["no_contests"], got["unmatched"], got["out"]) == (1, 0, out)
    assert _csv_rows(out / "fights.csv") == 2 and _csv_rows(out / "odds.csv") == 3
    assert list(got["tables"]) == ["fights.csv", "fight_stats.csv", "fighters.csv", "odds.csv"]


def test_fetch_all_refuses_an_empty_table_and_writes_nothing(tmp_path, monkeypatch):
    up = _upstream()
    up["tott"] = up["tott"].iloc[0:0]
    _patch_net(monkeypatch, up)
    with pytest.raises(ValueError, match="fighters.csv is empty"):
        data.fetch_all(str(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_fetch_all_allows_exactly_one_percent_shrinkage_but_not_more(tmp_path, monkeypatch):
    # 100 fights on disk; upstream with 99 is -1% (fine), 98 is not
    (tmp_path / "fights.csv").write_text("date\n" + "x\n" * 100)
    for n, ok in ((99, True), (98, False)):
        _patch_net(monkeypatch, _upstream(n))
        if ok:
            data.fetch_all(str(tmp_path))
            assert _csv_rows(tmp_path / "fights.csv") == 99
            (tmp_path / "fights.csv").write_text("date\n" + "x\n" * 100)
        else:
            with pytest.raises(ValueError, match="shrank from 100 to 98"):
                data.fetch_all(str(tmp_path))
            assert _csv_rows(tmp_path / "fights.csv") == 100


def test_a_shrunk_table_blocks_the_whole_write_not_just_itself(tmp_path, monkeypatch):
    (tmp_path / "odds.csv").write_text("date\n" + "x\n" * 50)
    (tmp_path / "fights.csv").write_text("date\nold\n")
    _patch_net(monkeypatch, _upstream())
    with pytest.raises(ValueError, match="odds.csv shrank"):
        data.fetch_all(str(tmp_path))
    assert (tmp_path / "fights.csv").read_text() == "date\nold\n"
    assert not (tmp_path / "fight_stats.csv").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fights.csv", "odds.csv"]


def test_a_failed_download_leaves_existing_data_untouched(tmp_path, monkeypatch):
    (tmp_path / "fights.csv").write_text("date\nold\n")
    _patch_net(monkeypatch, _upstream())

    def boom(url, timeout=120):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(data, "download", boom)
    with pytest.raises(urllib.error.URLError, match="<urlopen error offline>"):
        data.fetch_all(str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == ["fights.csv"]
    assert (tmp_path / "fights.csv").read_text() == "date\nold\n"


def test_a_crash_while_writing_temp_files_removes_them_and_keeps_the_old_tables(tmp_path, monkeypatch):
    (tmp_path / "fights.csv").write_text("date\nold\n")
    _patch_net(monkeypatch, _upstream())
    real = pd.DataFrame.to_csv
    calls = []

    def flaky(self, path, *a, **kw):
        calls.append(path)
        if len(calls) == 3:
            raise OSError("disk full")
        return real(self, path, *a, **kw)

    monkeypatch.setattr(pd.DataFrame, "to_csv", flaky)
    with pytest.raises(OSError, match="disk full"):
        data.fetch_all(str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == ["fights.csv"]
    assert (tmp_path / "fights.csv").read_text() == "date\nold\n"


def test_fights_are_swapped_in_last_so_a_crash_never_leaves_it_ahead_of_its_stats(tmp_path, monkeypatch):
    _patch_net(monkeypatch, _upstream())
    order = []
    real = os.replace

    def spy(src, dst):
        order.append(Path(dst).name)
        return real(src, dst)

    monkeypatch.setattr(data.os, "replace", spy)
    data.fetch_all(str(tmp_path))
    assert order[-1] == "fights.csv" and sorted(order) == sorted(set(order)) and len(order) == 4


def test_download_sends_a_user_agent_and_a_finite_timeout(monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"a,b\n1,2\n"

    def fake(req, timeout=None):
        seen.update(timeout=timeout, ua=req.get_header("User-agent"), url=req.full_url)
        return Resp()

    monkeypatch.setattr(data.urllib.request, "urlopen", fake)
    assert data.download("http://x.test/f.csv") == b"a,b\n1,2\n"
    assert seen == {"timeout": 120, "ua": "ufc-analyzer", "url": "http://x.test/f.csv"}
    assert data.download("http://x.test/f.csv", timeout=7) and seen["timeout"] == 7
    assert data.download_csv("http://x.test/f.csv").to_dict("list") == {"a": [1], "b": [2]}


# --- scripts/ufc_fetch.py -------------------------------------------------------------------------


def _script():
    spec = importlib.util.spec_from_file_location("ufc_fetch_under_test", ROOT / "scripts" / "ufc_fetch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_got(tmp_path):
    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2021-02-03"]),
            "fighter_a": ["A", "C"],
            "fighter_b": ["B", "D"],
            "result": [1.0, 0.5],
        }
    )
    t = {
        "fights.csv": fights,
        "fighters.csv": pd.DataFrame({"name": ["A"]}),
        "fight_stats.csv": pd.DataFrame({"x": [1, 2, 3]}),
        "odds.csv": pd.DataFrame({"date": pd.to_datetime(["2015-01-01", "2016-05-05"])}),
    }
    return {"tables": t, "no_contests": 7, "unmatched": 3, "out": tmp_path}


def test_fetch_script_summarises_the_download(tmp_path, monkeypatch, capsys):
    mod = _script()
    seen = {}
    monkeypatch.setattr(mod, "fetch_all", lambda d: seen.setdefault("dir", d) and _fake_got(tmp_path))
    monkeypatch.setattr(sys, "argv", ["ufc_fetch.py", "--data-dir", "elsewhere"])
    mod.main()
    out = capsys.readouterr().out
    assert seen["dir"] == "elsewhere"
    assert "2020-01-01 .. 2021-02-03" in out and "2015-01-01 .. 2016-05-05" in out
    lines = {" ".join(line.split()) for line in out.splitlines()}
    assert "fights 2 2020-01-01 .. 2021-02-03" in lines
    assert "fighters 4 (1 with a profile)" in lines
    assert "fight stats 3 fighter-fight rows" in lines
    assert "draws 1" in lines
    assert "7 no-contests, 3 fights" in out


@pytest.mark.parametrize(
    "exc",
    [
        urllib.error.URLError("dns"),
        TimeoutError("slow"),
        http.client.IncompleteRead(b"x"),
        ValueError("bad"),
        KeyError("k"),
    ],
)
def test_fetch_script_exits_with_a_friendly_message_on_a_failed_download(monkeypatch, exc):
    mod = _script()

    def fail(d):
        raise exc

    monkeypatch.setattr(mod, "fetch_all", fail)
    monkeypatch.setattr(sys, "argv", ["ufc_fetch.py"])
    with pytest.raises(SystemExit, match="^Download failed .*no data was written") as err:
        mod.main()
    assert "Download failed" in str(err.value) and "no data was written" in str(err.value)


def test_fetch_script_defaults_to_the_data_directory(monkeypatch, tmp_path):
    mod = _script()
    seen = []
    monkeypatch.setattr(mod, "fetch_all", lambda d: seen.append(d) or _fake_got(tmp_path))
    monkeypatch.setattr(sys, "argv", ["ufc_fetch.py"])
    mod.main()
    assert seen == ["data"]


# --- model fit path -------------------------------------------------------------------------------


def test_fit_treats_missing_values_as_zero_and_ignores_constant_zero_columns():
    X = np.array([[1.0, np.nan, 0.0], [-1.0, 2.0, 0.0], [2.0, -2.0, 0.0], [-2.0, 1.0, 0.0]])
    y = np.array([1.0, 0.0, 1.0, 0.0])
    m = fit(X, y)
    clean = fit(np.nan_to_num(X), y)
    assert np.allclose(m.coef, clean.coef) and np.allclose(m.scale, clean.scale)
    assert m.scale[2] == 1.0 and m.coef[2] == 0.0
    assert m.scale[0] == pytest.approx(np.sqrt((1 + 1 + 4 + 4) / 4))
    assert m.coef[0] > 0


def test_predict_is_symmetric_and_fills_missing_differences_with_zero():
    m = LogisticModel(scale=np.array([2.0, 1.0]), coef=np.array([1.0, -0.5]))
    X = np.array([[4.0, 2.0], [np.nan, 2.0], [0.0, 0.0]])
    p = predict(m, X)
    assert p[0] == pytest.approx(1 / (1 + np.exp(-(2 - 1))))
    assert p[1] == pytest.approx(1 / (1 + np.exp(1.0)))
    assert p[2] == 0.5
    assert predict(m, -X)[0] == pytest.approx(1 - p[0])


def _wf_frame(years, results, seed=0):
    rng = np.random.default_rng(seed)
    fights = pd.DataFrame({"date": pd.to_datetime([f"{y}-06-01" for y in years]), "result": results})
    X = pd.DataFrame(rng.normal(size=(len(years), len(FEATURES))), columns=FEATURES)
    return fights, X


def test_walk_forward_model_trains_only_on_earlier_years_and_never_on_draws():
    years = [2008] * 6 + [2009] * 6 + [2010] * 4 + [2011] * 4
    results = [1.0, 0.0] * 6 + [1.0, 0.0, 0.5, 0.5] + [0.0, 1.0, 0.5, 1.0]
    fights, X = _wf_frame(years, results)
    p = walk_forward_model(fights, X)
    y = np.array(results)
    yr = np.array(years)
    Xv = X.to_numpy()
    assert np.isnan(p[yr < 2010]).all() and not np.isnan(p[yr >= 2010]).any()
    train = (yr < 2010) & (y != 0.5)
    assert np.allclose(p[yr == 2010], predict(fit(Xv[train], y[train], PREFIGHT_L2), Xv[yr == 2010]))
    train = (yr < 2011) & (y != 0.5)
    assert np.allclose(p[yr == 2011], predict(fit(Xv[train], y[train], PREFIGHT_L2), Xv[yr == 2011]))
    assert train.sum() == 12 + 2 + 0  # 2010's two draws are excluded, 2010 itself is in


def test_walk_forward_model_first_year_is_a_parameter_and_gap_years_stay_nan():
    years = [2012] * 8 + [2014] * 4
    fights, X = _wf_frame(years, [1.0, 0.0] * 6)
    p = walk_forward_model(fights, X, first_year=2013)
    assert np.isnan(p[:8]).all() and not np.isnan(p[8:]).any()


# --- features glue --------------------------------------------------------------------------------


def test_keyed_fights_prefers_athlete_ids_and_splits_the_two_bruno_silvas():
    fights = pd.DataFrame(
        {
            "fighter_a": ["Bruno Silva", "Bruno Silva", "Bruno Silva", "Cy"],
            "fighter_b": ["X", "Y", "Z", "Bruno Silva"],
            "weight_class": ["Flyweight Bout", "Middleweight Bout", "Heavyweight Bout", "Open"],
            "fighter_a_id": [None, None, None, "c1"],
            "fighter_b_id": ["x1", "y1", "z1", "99"],
        }
    )
    keyed = keyed_fights(fights)
    assert keyed["fighter_a"].tolist() == ["3895544", "4333158", "Bruno Silva", "c1"]
    assert keyed["fighter_b"].tolist() == ["x1", "y1", "z1", "99"]
    assert fights["fighter_a"].tolist()[0] == "Bruno Silva"  # the input is not modified


def test_keyed_fights_without_id_columns_falls_back_to_names():
    fights = pd.DataFrame({"fighter_a": ["A", "B"], "fighter_b": ["B", "A"]})
    assert keyed_fights(fights)[["fighter_a", "fighter_b"]].values.tolist() == [["A", "B"], ["B", "A"]]


def test_form_last3_keeps_only_three_results_and_totals_decay_over_two_years():
    hist = FighterHistory(NO_PROFILES, k=32)
    day = pd.Timestamp("2020-01-01")
    for i, r in enumerate([0.0, 1.0, 1.0, 0.5]):
        hist.update("A", f"o{i}", r, day + pd.Timedelta(days=i), "Decision", 15.0, None, None)
    assert hist.side("A", day + pd.Timedelta(days=9))["form_last3"] == pytest.approx(2.5 / 3)
    assert hist.record["A"]["fights"] == 4
    stats = {
        "sig_landed": 10,
        "sig_attempted": 20,
        "td_landed": 0,
        "td_attempted": 0,
        "sub_att": 0,
        "kd": 0,
        "ctrl_sec": 0,
    }
    h = FighterHistory(NO_PROFILES, k=32)
    h.update("A", "B", 1.0, day, "Decision", 10.0, stats, stats)
    h.update("A", "C", 1.0, day + pd.Timedelta(days=730), "Decision", 10.0, stats, stats)
    assert h.totals["A"]["minutes"] == pytest.approx(10 / 2 + 10)
    assert h.totals["A"]["sig_landed"] == pytest.approx(10 / 2 + 10)


def test_build_features_scores_a_card_before_it_updates_and_pairs_stats_with_the_right_corner():
    day = pd.Timestamp("2020-01-01")
    fights = pd.DataFrame(
        {
            "date": [day, day, day + pd.Timedelta(days=30)],
            "event": ["E", "E", "F"],
            "bout": ["A vs. B", "A vs. C", "A vs. D"],
            "fighter_a": ["A", "A", "A"],
            "fighter_b": ["B", "C", "D"],
            "result": [1.0, 1.0, 1.0],
            "method": ["KO/TKO"] * 3,
            "minutes": [5.0] * 3,
        }
    )
    row = {"sig_attempted": 10, "td_landed": 0, "td_attempted": 0, "sub_att": 0, "kd": 0, "ctrl_sec": 0}
    stats = pd.DataFrame(
        [
            {"event": "E", "bout": "A vs. B", "fighter": "A", "sig_landed": 9, **row},
            {"event": "E", "bout": "A vs. B", "fighter": "B", "sig_landed": 1, **row},
        ]
    )
    X, hist = build_features(fights, stats, NO_PROFILES, 32)
    assert X.loc[0, "ufc_fights_diff"] == X.loc[1, "ufc_fights_diff"] == 0
    assert X.loc[0, "elo_logit"] == X.loc[1, "elo_logit"] == 0
    assert X.loc[2, "ufc_fights_diff"] == 2
    assert hist.totals["A"]["sig_landed"] > 0 and hist.totals["B"]["sig_landed"] > 0
    assert hist.totals["A"]["sig_landed"] > hist.totals["B"]["sig_landed"]
    assert hist.totals["A"]["sig_absorbed"] < hist.totals["B"]["sig_absorbed"]
    assert hist.totals["C"]["minutes"] == 0  # no stats row: no totals, but the fight still counts
    assert hist.record["C"]["fights"] == 1
    assert hist.names == {"A": "A", "B": "B", "C": "C", "D": "D"}


def test_a_finish_counts_for_the_winner_and_against_the_loser_only():
    hist = FighterHistory(NO_PROFILES, k=32)
    hist.update("A", "B", 1.0, DAY, "KO/TKO", 5.0, None, None)
    hist.update("A", "C", 0.0, DAY + pd.Timedelta(days=60), "Submission - Armbar", 5.0, None, None)
    hist.update("A", "D", 1.0, DAY + pd.Timedelta(days=90), "Decision - Split", 15.0, None, None)
    later = DAY + pd.Timedelta(days=200)
    a, b, c = (hist.side(n, later) for n in "ABC")
    assert (a["finish_rate"], a["finished_rate"]) == (pytest.approx(1 / 3), pytest.approx(1 / 3))
    assert (b["finish_rate"], b["finished_rate"]) == (0, 1)
    assert (c["finish_rate"], c["finished_rate"]) == (1, 0)
