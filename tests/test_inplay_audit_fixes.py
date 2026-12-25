import json
import runpy
import sys
from contextlib import closing
from pathlib import Path

import pytest

from scripts import ufc_danger, ufc_proof, ufc_reproduce
from scripts import ufc_fight_state as state
from tests.test_fight_state import PLAYS
from tests.test_inplay import raw_cards
from tests.test_model_files import _saved
from ufc_analyzer import inplay


@pytest.fixture
def cards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = Path("data")
    data.mkdir()
    raw_cards(data)
    with closing(state.db()) as db, db:
        for year in range(2023, 2027):
            for i, b in enumerate(("Bravo", "Bravox", "Bravoxx")):
                db.execute(
                    "insert into fights values(?,?,?,?,?)",
                    (f"{year}-{i}", f"{year}-03-01", "Alpha", b, json.dumps(PLAYS)),
                )
    return data


def test_training_logits_hold_out_the_whole_event_day(cards):
    d = state.dataset()
    past = d[d.date < "2026"]
    full = inplay.train(past, 1) | {"l2": 1}
    held_out = inplay.train(past[past.date < "2025"], 1)
    rows = state.samples(full, past)
    for year, model in [("2025", held_out), ("2026", full)]:
        # Three fights per date, one prediction at each round break.
        actual = [r[5] for r in rows if r[1].startswith(year) and r[4] in (300, 600)]
        expected = [
            state.fs._logit(inplay.score(model, r.x, r.c)["a"])
            for r in d[d.date.str.startswith(year)].itertuples()
        ]
        assert len(actual) == 6
        assert actual == pytest.approx(expected)


def test_fight_state_stages_both_outputs_before_replacing(cards, monkeypatch):
    weights = cards / "inround_weights.json"
    report = cards / "report.json"
    weights.write_text("previous")
    report.write_text("previous")
    monkeypatch.setattr(sys, "argv", ["ufc_fight_state", "--out", "missing/report.json"])
    with pytest.raises(SystemExit, match="does not exist"):  # was an uncaught FileNotFoundError after the run
        runpy.run_path(state.__file__, run_name="__main__")
    assert weights.read_text() == "previous"
    with weights.open() as old_weights, report.open() as old_report:
        monkeypatch.setattr(sys, "argv", ["ufc_fight_state", "--out", str(report)])
        runpy.run_path(state.__file__, run_name="__main__")
        assert old_weights.read() == old_report.read() == "previous"
    assert json.loads(weights.read_text())["l2"] == json.loads(report.read_text())["in_round"]["chosen_l2"]


@pytest.mark.parametrize("name", ["model.json", "reproduction.json"])
def test_save_replaces_instead_of_truncating(tmp_path, monkeypatch, name):
    path = tmp_path / name
    path.write_text("previous")
    with path.open() as old:
        if name == "model.json":
            _saved(tmp_path, {})
        else:
            record = {"verdict": "inconclusive", "note": "inputs missing"}
            monkeypatch.setattr(ufc_reproduce, "reproduce", lambda **kwargs: record)
            ufc_reproduce.main(["--out", str(path)])
        assert old.read() == "previous"
    assert json.loads(path.read_text())


def test_reproduce_can_publish_into_copied_danger_directory(tmp_path):
    real_data = tmp_path / "real"
    source = real_data / "danger"
    stage = ufc_danger.dg.DangerStage()
    ufc_danger.publish(source, [{"generation": 0}], stage, '{"generation": 0}')
    (source / "windows.jsonl").write_text("[]\n")
    original_entries = set(source.iterdir())
    files = ("labels.jsonl", "danger.json", "report.json", "windows.jsonl")
    original_outputs = [(source / name).read_bytes() for name in files]
    original_generation = (source / ".danger-current").readlink()

    copied_data = tmp_path / "copied"
    ufc_reproduce.link_data(real_data, copied_data, ufc_reproduce.REPORTS["danger"]["copied"])
    copied = copied_data / "danger"
    assert [(copied / name).read_bytes() for name in files] == original_outputs
    for generation in (1, 2):
        record = {"generation": generation}
        ufc_danger.publish(copied, [record], stage, json.dumps(record))
        assert json.loads((copied / "report.json").read_text()) == record
        assert json.loads((copied / "labels.jsonl").read_text()) == record
    assert (source / ".danger-current").readlink() == original_generation
    assert set(source.iterdir()) == original_entries
    assert [(source / name).read_bytes() for name in files] == original_outputs


def test_g4_gates_paired_brier_and_displays_calibration():
    metrics = {"n": 10, "brier": 0.3, "accuracy": 0.5, "reliability": [[10, 0.9, 0.5]]}
    report = dict.fromkeys(("state", "round_model", "elo_only"), metrics)
    report["split"] = {"test_fights": 5}
    report["ablation"] = {"with_video": {"paired_brier_ci": [-0.1, -0.01]}}
    gate = ufc_proof.g4(report)
    assert gate["status"] == "passed"
    assert "paired brier" in gate["title"].lower() and "calibrat" not in gate["title"].lower()
    assert any(b["type"] == "calib" and b["bins"] == metrics["reliability"] for b in gate["blocks"])
