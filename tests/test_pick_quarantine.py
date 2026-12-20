import pandas as pd
import pytest
from test_live_site import _tables
from test_live_versioning import CARD, NOW

from ufc_analyzer.live import LOG_COLUMNS, append_picks, make_picks, read_log, train_live


@pytest.mark.parametrize("cut_after", ["bout_order", "fighter_2", "edge_2", "predicted_at"])
def test_torn_pick_is_quarantined_without_blocking_its_replacement(tmp_path, cut_after):
    path = tmp_path / "picks.csv"
    pick = {
        "fight_id": "001",
        "event": "Fight Night",
        "start": "2030-01-05T23:00:00Z",
        "bout_order": 0,
        "fighter_1": "Alpha",
        "fighter_2": "Bravo",
        "p_1": 0.6,
        "p_elo_1": 0.55,
        "known_1": False,
        "known_2": True,
        "predicted_at": "2030-01-05T20:00:00Z",
    }
    picks = pd.DataFrame([pick], columns=LOG_COLUMNS)
    existing = picks.assign(fight_id="002")
    torn = picks.assign(predicted_at="2030-01-05T20:").loc[:, :cut_after].to_csv(index=False, header=False)
    torn = torn.rstrip("\n")
    original = existing.to_csv(index=False) + torn
    path.write_text(original)

    log, added = append_picks(path, picks)

    assert added == 1
    assert list(log["fight_id"]) == ["002", "001"]
    assert list(log["p_1"]) == [0.6, 0.6]
    assert log["p_market_1"].isna().all()
    assert path.read_text().startswith(original + "\n")
    assert append_picks(path, picks)[1] == 0
    assert read_log(path).equals(log)
    quarantined = pd.read_csv(path.with_suffix(".quarantine.csv"), dtype={"fight_id": str})
    assert list(quarantined["fight_id"]) == ["001"]
    if cut_after == "predicted_at":
        assert quarantined["predicted_at"].tolist() == ["2030-01-05T20:"]
    else:
        assert quarantined["predicted_at"].isna().all()


def test_torn_versioned_pick_does_not_block_complete_forecast(tmp_path):
    path = tmp_path / "picks.csv"
    picks = make_picks(CARD, train_live(_tables()), NOW)
    torn = picks.to_csv(index=False).rstrip()[:-5]
    path.write_text(torn)
    log, added = append_picks(path, picks)
    assert added == 1
    assert log.logged_at.tolist() == ["2030-01-05T19:00:00Z"]
    assert path.read_text().startswith(torn + "\n")
