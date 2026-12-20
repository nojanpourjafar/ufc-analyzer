import pandas as pd
import pytest

from scripts import ufc_predict, ufc_replay_page
from ufc_analyzer.elo import run_elo
from ufc_analyzer.features import build_features


def _fights(rows):
    df = pd.DataFrame(rows, columns=["date", "event", "bout", "fighter_a", "fighter_b", "result"])
    df["date"] = pd.to_datetime(df["date"])
    df["method"] = "Decision"
    df["minutes"] = 15.0
    return df


def _history():
    fights = _fights(
        [
            ("2020-01-01", "e1", "b1", "Bruno Silva", "Ann", 1.0),
            ("2020-02-01", "e2", "b2", "Bruno Silva", "Bob", 1.0),
        ]
    )
    fights["fighter_a_id"] = ["1", "2"]
    fights["fighter_b_id"] = ["10", "11"]
    fighters = pd.DataFrame({"name": ["x"], "height_in": [70.0], "reach_in": [70.0], "dob": [pd.NaT]})
    fights = fights.sort_values("date")
    _, hist = build_features(fights, pd.DataFrame(columns=["event", "bout", "fighter"]), fighters, 32.0)
    return hist


def test_shared_name_asks_for_an_id_not_a_blank_fighter(capsys):
    hist = _history()
    with pytest.raises(SystemExit) as e:
        ufc_predict.resolve("Bruno Silva", hist)
    msg = str(e.value)
    assert "More than one fighter" in msg and "1:" in msg and "2:" in msg and "2020-02-01" in msg
    assert ufc_predict.resolve("2", hist) == "2"
    assert ufc_predict.resolve("ann", hist) == "10"


def test_same_day_bouts_do_not_see_each_other():
    fights = _fights(
        [
            ("2020-01-01", "e", "b1", "A", "B", 1.0),
            ("2020-01-01", "e", "b2", "A", "C", 1.0),
        ]
    )
    probs, _ = run_elo(fights)
    X, _ = build_features(
        fights,
        pd.DataFrame(columns=["event", "bout", "fighter"]),
        pd.DataFrame({"name": ["A"], "height_in": [70.0], "reach_in": [70.0], "dob": [pd.NaT]}),
        32.0,
    )
    assert probs[1] == 0.5 and X["elo_logit"].iloc[1] == 0.0  # forecast made before the night


def test_paper_sentence_comes_from_the_scenarios():
    data = {"KXUFCFIGHT": {"15": {"net": -1.5, "trades": [{"cost": 10.0}, {"cost": 5.25}]}}}
    assert ufc_replay_page.paper_sentence(data) == (
        "The paper simulation lost $1.50 on $15.25 of hypothetical entries."
    )
    data["KXUFCFIGHT"]["15"]["net"] = 2.0
    assert "made $2.00" in ufc_replay_page.paper_sentence(data)
