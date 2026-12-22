import sys

import numpy as np
import pandas as pd
import pytest
from test_prefight_features import PROFILES, STATS_A, STATS_B

from scripts import ufc_predict
from ufc_analyzer.data import to_fight_stats
from ufc_analyzer.elo import run_elo
from ufc_analyzer.features import FEATURES, FighterHistory, build_features
from ufc_analyzer.model import walk_forward_model


def bouts(dates):
    return pd.DataFrame({"date": dates}).assign(
        event="Card", bout="A vs. B", fighter_a="A", fighter_b="B", result=1.0, method="Decision", minutes=15
    )


def test_predict_trains_only_through_yesterday(tmp_path, monkeypatch, capsys):
    today = pd.Timestamp.today().normalize()
    fights = bouts([pd.Timestamp("2009-01-01"), today, today + pd.Timedelta(days=1)])
    fights.to_csv(tmp_path / "fights.csv", index=False)
    PROFILES.to_csv(tmp_path / "fighters.csv", index=False)
    (tmp_path / "fight_stats.csv").write_text("event,bout,fighter\n")
    (tmp_path / "odds.csv").write_text("date\n")
    monkeypatch.setattr(sys, "argv", ["ufc_predict", "A", "B", "--data-dir", str(tmp_path)])
    ufc_predict.main()
    assert "Trained on 1 fights through 2009-01-01" in capsys.readouterr().out


def test_same_day_times_do_not_leak_results_into_later_bouts():
    fights = bouts(pd.to_datetime(["2024-01-01 17:00", "2024-01-01 21:00", "2024-01-02 09:00"]))
    stats = pd.DataFrame(columns=["event", "bout", "fighter"])
    rows, _ = build_features(fights, stats, PROFILES, 32)
    assert rows.elo_logit.iloc[1] == 0
    assert rows.elo_logit.iloc[2] > 0
    assert run_elo(fights)[0][1] == 0.5


def test_missing_statistics_do_not_count_as_zero_per_minute_or_misses():
    hist = FighterHistory(PROFILES, 32)
    day = pd.Timestamp("2020-01-01")
    missing = dict(STATS_A, ctrl_sec=np.nan, sig_landed=np.nan, kd=np.nan, sub_att=np.nan, td_landed=np.nan)
    hist.update("A", "B", 1, day, "Decision", 15, missing, STATS_B)
    a, b = hist.side("A", day), hist.side("B", day)
    assert a["ctrl_share"] == pytest.approx(0.2)
    assert a["kd_per15"] == pytest.approx(0.3)
    assert a["sub_att_per15"] == pytest.approx(0.5)
    assert a["sig_landed_pm"] == b["sig_absorbed_pm"] == 4
    assert a["sig_accuracy"] == pytest.approx(0.45)
    assert b["sig_defence"] == pytest.approx(0.55)
    assert a["td_per15"] == pytest.approx(1.5)
    assert a["td_accuracy"] == pytest.approx(0.4)
    assert b["td_defence"] == pytest.approx(0.6)
    assert b["sig_landed_pm"] == pytest.approx(70 / 30)


def test_same_card_rematch_cannot_pool_two_round_ones():
    raw = pd.DataFrame(
        [
            (
                "UFC - Ultimate Japan",
                "Kazushi Sakuraba vs. Marcus Silveira",
                "Round 1",
                "Marcus Silveira",
                "1 of 2",
            ),
            (
                "UFC - Ultimate Japan",
                "Kazushi Sakuraba vs. Marcus Silveira",
                "Round 1",
                "Marcus Silveira",
                "4 of 10",
            ),
        ],
        columns=["EVENT", "BOUT", "ROUND", "FIGHTER", "SIG.STR."],
    ).assign(KD=0, TD="0 of 0", CTRL="--")
    raw["SUB.ATT"] = 0
    assert to_fight_stats(raw).empty


def test_partial_round_measurements_do_not_become_full_fight_totals():
    raw = pd.DataFrame(
        {
            "EVENT": "E",
            "BOUT": "A vs. B",
            "ROUND": ["Round 1", "Round 2"],
            "FIGHTER": "A",
            "KD": 1,
            "SIG.STR.": "1 of 2",
            "TD": "0 of 0",
            "SUB.ATT": 0,
            "CTRL": ["1:00", "--"],
        }
    )
    row = to_fight_stats(raw).iloc[0]
    assert pd.isna(row.ctrl_sec)
    assert row.kd == 2


def test_missing_result_cannot_poison_elo():
    fights = bouts(pd.to_datetime(["2009-01-01", "2010-01-01"]))
    fights.loc[0, "result"] = np.nan
    with pytest.raises(ValueError, match="result"):
        run_elo(fights)


@pytest.mark.parametrize("result", [np.nan, 0.5])
def test_no_decisive_history_cannot_produce_a_nan_forecast(result):
    fights = bouts(pd.to_datetime(["2009-01-01", "2010-01-01"]))
    fights.loc[0, "result"] = result
    features = pd.DataFrame(1.0, index=fights.index, columns=FEATURES)
    with pytest.raises(ValueError, match="decisive"):
        walk_forward_model(fights, features)


def test_predict_name_cannot_silently_select_the_idless_namesake():
    fights = bouts(pd.to_datetime(["2009-01-01", "2010-01-01"])).assign(fighter_a_id=[None, "42"])
    stats = pd.DataFrame(columns=["event", "bout", "fighter"])
    _, hist = build_features(fights, stats, PROFILES, 32)
    with pytest.raises(SystemExit, match="More than one fighter"):
        ufc_predict.resolve("A", hist)
    assert ufc_predict.resolve("42", hist) == "42"
