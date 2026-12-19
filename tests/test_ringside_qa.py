"""Public ESPN identity shapes against a synthetic UFCStats card."""

import pytest

from scripts import ufc_ringside as desk


@pytest.fixture
def feed(tmp_path, monkeypatch):
    monkeypatch.setattr(desk.history, "ROOT", tmp_path)
    (tmp_path / "ufc_event_details.csv").write_text('EVENT,DATE\nTest,"June 14, 2026"\n')
    (tmp_path / "ufc_fight_results.csv").write_text(
        "EVENT,BOUT,OUTCOME,WEIGHTCLASS,METHOD,ROUND,TIME,TIME FORMAT\n"
        "Test,Derrick Lewis vs. Josh Hokit,W/L,Open,KO/TKO,1,3:00,3 Rnd (5-5-5)\n"
    )
    payloads = {
        "600058854": {"date": "2026-06-15T00:00Z"},
        "600058693": {"date": "2026-04-04T21:00Z"},
        "401868926": {"competitors": [{"id": "2560713"}, {"id": "4049391"}], "description": "3 Rnd (5-5-5)"},
        "401862305": {"competitors": [{"id": "4420893"}, {"id": "4801725"}], "description": "3 Rnd (5-5-5)"},
        "2560713": {"displayName": "Derrick Lewis"},
        "4049391": {"displayName": "Josh Hokit"},
        "4420893": {"displayName": "Melissa Gatto"},
        "4801725": {"displayName": "Dione Barbosa"},
    }
    monkeypatch.setattr(desk, "get", lambda url: payloads[url.rsplit("/", 1)[1]])


def test_utc_midnight_never_consumes_local_card_result(feed):
    fight = desk.live_fight("600058854/competitions/401868926")
    assert [prior[0] for prior in fight.priors] == [1500, 1500]


def test_replay_and_live_use_same_side_for_labels_and_stats(feed):
    fight = desk.live_fight("600058693/competitions/401862305")
    assert list(zip(fight.names, fight.ids)) == [("Dione Barbosa", "4801725"), ("Melissa Gatto", "4420893")]


@pytest.mark.parametrize("outcome,method", [("D/D", "Decision - Majority"), ("NC/NC", "Overturned")])
def test_scalar_bouts_available_for_replay_only(feed, tmp_path, outcome, method):
    path = tmp_path / "ufc_fight_results.csv"
    path.write_text(path.read_text().replace("W/L", outcome).replace("KO/TKO", method))
    assert list(desk.history.history()) == []
    ((fight, total, _, a, b),) = desk.history.replay_history()
    assert (fight.fighter_a, fight.fighter_b, total) == ("Derrick Lewis", "Josh Hokit", 3)
    assert a[0] == b[0] == 1500
