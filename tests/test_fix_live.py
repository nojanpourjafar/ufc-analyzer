import pandas as pd
import pytest
from test_feed_robustness import START, board, both_odds, bouts, run
from test_live_site import _tables

from ufc_analyzer import espn, live, site


@pytest.fixture(scope="module")
def model():
    tables = _tables()
    return tables, live.train_live(tables)


def moved(days):
    sb = board()
    sb["events"][0].update(id="701", name="UFC 901: Moved")
    for comp in bouts(sb):
        comp["id"] = str(int(comp["id"]) + 100)
        comp["date"] = comp["date"].replace("03-14", f"03-{14 + days}")
    return sb


def results(day):
    return pd.DataFrame(
        {
            "date": pd.Timestamp(f"2099-03-{day}"),
            "fighter_a": ["Ben Beta", "Cal Gamma"],
            "fighter_b": ["Joao Alpha", "Dan Delta"],
            "result": [0.0, 0.5],
        }
    )


def test_move_keeps_forecasts_on_card_and_grades_new_date(tmp_path, monkeypatch, model):
    original = run(tmp_path, monkeypatch, model, board(), both_odds())
    path = tmp_path / "predictions/picks.csv"
    before = path.read_bytes()
    sb = moved(4)
    run(tmp_path, monkeypatch, model, sb)
    log = live.read_log(path)
    assert path.read_bytes() == before
    card = site.current_card(log, START + pd.Timedelta(days=3), espn.parse_card(sb))
    assert sorted(card.fight_id) == ["7101", "7102"]
    assert card.start.min() == START + pd.Timedelta(days=4)
    assert card.sort_values("fight_id").p_1.tolist() == original.p_1.tolist()
    graded = live.grade(log, results(18), START + pd.Timedelta(days=9))
    assert graded.result_1.tolist() == [1.0, 0.5]


def test_completed_bouts_can_rematch_in_a_week(tmp_path, monkeypatch, model):
    run(tmp_path, monkeypatch, model, board())
    tables, lm = model
    current = (tables | {"fights": results(14)}, lm)
    log = run(tmp_path, monkeypatch, current, moved(7), now="2099-03-16T12:00Z")
    assert sorted(log.fight_id) == ["7001", "7002", "7101", "7102"]


def test_suffix_replacement_uses_athlete_id(tmp_path, monkeypatch, model):
    sb = board()
    fighter = bouts(sb)[0]["competitors"][0]
    fighter["athlete"]["displayName"] += " Jr."
    run(tmp_path, monkeypatch, model, sb)
    fighter["id"] = "15"
    fighter["athlete"]["displayName"] = "Joao Alpha Sr."
    log = run(tmp_path, monkeypatch, model, sb)
    assert log.fighter_1.tolist() == ["Joao Alpha Jr.", "Cal Gamma", "Joao Alpha Sr."]


@pytest.mark.parametrize("bad", [None, "not-a-date"])
def test_invalid_start_excludes_only_its_event(tmp_path, monkeypatch, model, bad):
    sb = board()
    sb["events"][0]["date"] = bouts(sb)[0]["date"] = bad
    sb["events"].extend(moved(4)["events"])
    log = run(tmp_path, monkeypatch, model, sb)
    assert sorted(log.fight_id) == ["7101", "7102"]


def test_repeat_check_handles_nat():
    card = espn.parse_card(board())
    assert not live._is_repeat(card.assign(start=pd.NaT), card).any()


def test_title_follows_selected_bout():
    roster = pd.concat([espn.parse_card(moved(4)), espn.parse_card(board())], ignore_index=True)
    card = site.current_card(roster.assign(event=roster.event + " old"), START, roster)
    assert set(card.event) == {"UFC 900: Alpha vs. Beta"}
