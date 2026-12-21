import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from test_doctor import tree
from test_py_fixes import pick
from test_ringside import fight

from scripts import ufc_containment, ufc_doctor, ufc_label_status
from ufc_analyzer.live import append_picks


def test_outcome_uses_only_winner_method_settlements():
    f = fight()
    f.results = {"a": "yes", "b": "no"}
    f.methods = {("b", "ko"): SimpleNamespace(result="no")}
    assert f.outcome() == {"winner": "a", "method": None}
    f.methods["a", "ko"] = SimpleNamespace(result="no")
    assert f.outcome()["method"] is None
    f.methods["a", "sub"] = SimpleNamespace(result="")
    assert f.outcome()["method"] is None
    f.methods["a", "sub"].result = "no"
    f.methods["b", "ko"].result = ""
    assert f.outcome()["method"] == "decision"
    f.methods["a", "ko"].result = "yes"
    assert f.outcome()["method"] == "ko"
    f.methods["a", "sub"].result = "yes"
    assert f.outcome()["method"] is None


def test_append_first_pick_once_per_batch(tmp_path):
    path = tmp_path / "picks.csv"
    pick("A", "C", 0.5).to_csv(path, index=False, lineterminator="\r\n")
    before = path.read_bytes()
    batch = pd.concat([pick("A", "B", 0.7), pick("B", "A", 0.4)])
    log, added = append_picks(path, batch)
    assert added == 1 and log["p_1"].tolist() == [0.5, 0.7]
    assert path.read_bytes().startswith(before)
    assert len(path.read_bytes().splitlines()) == 3


def test_region_presence_does_not_verify_overlap(tmp_path, monkeypatch, capsys):
    items = [{"fight_id": fid, "live": [(0, 150)]} for fid in ufc_containment.CONTACT]
    for item in items:
        cache = {"fight": item["fight_id"], "boxes": [], "live": item["live"], "frames": []}
        ufc_containment._save_cache(tmp_path / f"f_{item['fight_id']}.npz", cache)
    monkeypatch.setattr(ufc_containment, "load_index", lambda path: items)
    monkeypatch.setattr(ufc_containment, "replay", lambda data: [(0, (True, ["lost", "lost"]))])
    ufc_containment.score(tmp_path)
    out = capsys.readouterr().out
    assert "region presence 93/93" in out and "107/107 apart" in out
    assert "verified overlap: unknown" in out


def test_doctor_relative_archive(tmp_path, monkeypatch):
    tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert [row[0] for row in ufc_doctor.check_archive(Path("."))] == ["OK", "OK"]


def test_pace_validates_before_undo(tmp_path):
    path = tmp_path / "contact.jsonl"
    row = {"id": "a", "key": "k", "source": "person", "position": "apart", "received": 10}
    rows = [row, {}, {"id": "u", "undo": "a"}, dict(row, id="b", received=20)]
    path.write_text("\n".join(map(json.dumps, rows)))
    assert ufc_label_status.pace(path) == {"saves": 1, "sessions": 1, "median_seconds": None}
