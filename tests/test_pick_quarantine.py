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
    # a record cut right after predicted_at has legacy width, so it is closed with the seal
    seal = "," * len(LOG_COLUMNS) if cut_after == "predicted_at" else ""
    assert path.read_text().startswith(original + seal + "\n")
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


@pytest.mark.parametrize("sidecar", [False, True])
@pytest.mark.parametrize("tail", [b"102,Roberto Soldi\xc4", b'102,"open field\ncontinued'])
def test_raw_tail_is_saved_and_replaced(tmp_path, sidecar, tail):
    path = tmp_path / "picks.csv"
    lm = train_live(_tables())
    picks = make_picks(CARD, lm, NOW)
    append_picks(path, picks)
    target = path
    retry = picks.assign(fight_id="102")
    if sidecar:
        append_picks(path, retry)
        later = make_picks(CARD.assign(ml_1=-150, ml_2=130), lm, NOW + pd.Timedelta(hours=1))
        append_picks(path, later)
        retry = later.assign(fight_id="102")
        target = path.with_suffix(".lines.csv")
    before = target.read_bytes()
    target.write_bytes(before + tail)
    log, added = append_picks(path, retry)
    if sidecar:
        assert target.read_bytes().startswith(before + b"102,")
        assert tail not in target.read_bytes()
    else:  # the public log is append-only: the torn bytes stay, closed off, and the retry is appended after them
        assert target.read_bytes().startswith(before + tail)
        assert log.fight_id.tolist().count("102") == 1 and len(log) == len(picks) + 1
    assert any(p.read_bytes() == tail for p in tmp_path.glob(f"{target.stem}.quarantine*"))
    assert added == int(not sidecar)
    assert list(log.fight_id) == ["101", "102"]
    if sidecar:
        assert log.later_ml_1.tolist() == [-150, -150]
    assert append_picks(path, retry)[1] == 0


def test_failed_atomic_append_leaves_legacy_file_intact(tmp_path, monkeypatch):
    path = tmp_path / "picks.csv"
    picks = make_picks(CARD, train_live(_tables()), NOW)
    picks.assign(fight_id="001").loc[:, :"predicted_at"].to_csv(path, index=False)
    before = path.read_bytes()

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_write)
    with pytest.raises(OSError, match="disk full"):
        append_picks(path, picks)
    assert path.read_bytes() == before


def test_trailing_comma_is_not_a_legacy_forecast(tmp_path):
    path = tmp_path / "picks.csv"
    picks = make_picks(CARD.assign(event="UFC, main card"), train_live(_tables()), NOW)
    row = picks.loc[:, :"predicted_at"].to_csv(index=False, header=False).rstrip()
    path.write_text(",".join(LOG_COLUMNS) + "\n" + row + ",")
    log, added = append_picks(path, picks)
    assert added == 1
    assert log.logged_at.tolist() == ["2030-01-05T19:00:00Z"]
    assert read_log(path).equals(log)


def test_bad_boolean_does_not_hide_a_debut(tmp_path):
    from ufc_analyzer.site import _debuts

    path = tmp_path / "picks.csv"
    picks = make_picks(CARD, train_live(_tables()), NOW).assign(known_1=False, known_2=True)
    bad = picks.assign(fight_id="102", known_1="Tru")
    pd.concat([picks, bad]).to_csv(path, index=False)
    log = read_log(path)
    assert "F000 &middot; possible UFC debut" in _debuts(next(log.itertuples()))
    assert log.fight_id.tolist() == ["101"]


def test_log_numbers_are_exact_but_pandas_decides_validity(tmp_path):
    from ufc_analyzer.live import _numbers

    got = _numbers(pd.Series(["0.29214480664863646", "0.5_0", "", "x", "1e-3"]))
    assert got[0] == 0.29214480664863646 and got[4] == 0.001
    assert got[1:4].isna().all()
