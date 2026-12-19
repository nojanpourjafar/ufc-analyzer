import json
import sqlite3

import numpy as np
import pytest

from scripts import ufc_doctor
from scripts.ufc_ringside import pose_cache

BOXES, LIVE = [[1, 2, 3, 4], [5, 6, 7, 8]], [[0, 10]]


@pytest.fixture(autouse=True)
def stand_in_model(tmp_path, monkeypatch):
    """The cache key hashes the pose model, which a clean checkout does not ship."""
    stand_in_pose_model(tmp_path, monkeypatch)


def stand_in_pose_model(tmp_path, monkeypatch):
    from ufc_analyzer.vision import pose

    model = tmp_path / "model.onnx"
    model.write_bytes(b"stand-in model")
    monkeypatch.setattr(pose, "DEFAULT_MODEL", model)


def tree(tmp_path, cache=True):
    (tmp_path / "videos").mkdir()
    (tmp_path / "pose").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "videos" / "index.json").write_text(
        json.dumps(
            [{"fight_id": "f1", "path": "f1.mp4", "boxes": BOXES, "live": LIVE}]
        )  # no sha256, as in the raw index
    )
    (tmp_path / "videos" / "f1.mp4").write_bytes(b"not really a video")
    if cache:  # filed under the content hash, exactly where the page looks
        name, key, _ = pose_cache(
            json.loads((tmp_path / "videos" / "index.json").read_text())[0], tmp_path / "videos"
        )
        np.savez(tmp_path / "pose" / name.name, key=key, rows=np.zeros(1))
    with sqlite3.connect(tmp_path / "archive.sqlite") as db:
        db.execute("create table markets(ticker text primary key,archive integer,metadata text)")
        db.executemany(
            "insert into markets values(?,?,?)", [("KXUFCFIGHT-X-A", 1, "{}"), ("KXUFCMOV-X-A", 1, "{}")]
        )
    (tmp_path / "labels" / "audit.json").write_text("{}")
    (tmp_path / "labels" / "contact.jsonl").write_text(
        json.dumps({"id": "1", "key": "g:1", "position": "apart", "source": "s"}) + "\nnot json\n"
    )


def by(rows, name):
    return next(r for r in rows if r["check"] == name)


def test_current_cache_and_counts(tmp_path):
    tree(tmp_path)
    rows = ufc_doctor.run(tmp_path)
    assert by(rows, "pose f1")["status"] == "OK"
    assert by(rows, "archive winner")["status"] == "OK"
    assert by(rows, "labels")["status"] == "WARN" and "1 corrupt" in by(rows, "labels")["detail"]
    assert by(rows, "audit.json")["status"] == "OK"
    assert by(rows, "score-bug templates")["status"] == "WARN"
    assert not any(r["status"] == "FAIL" for r in rows if r["check"] in ("labels", "audit.json", "pose f1"))


def test_missing_cache_warns_with_build_command(tmp_path):
    tree(tmp_path, cache=False)
    row = by(ufc_doctor.run(tmp_path), "pose f1")
    assert row["status"] == "WARN" and "ufc_fightvision.py cache f1" in row["fix"]


def test_empty_tree_fails_and_exit_code(tmp_path, capsys):
    assert ufc_doctor.main(["--data", str(tmp_path), "--json"]) == 1
    rows = json.loads(capsys.readouterr().out)
    assert by(rows, "archive")["status"] == "FAIL"


def test_exit_zero_without_fail(tmp_path, capsys, monkeypatch):
    tree(tmp_path)
    monkeypatch.setattr(ufc_doctor, "check_models", lambda data: iter(()))
    assert ufc_doctor.main(["--data", str(tmp_path)]) == 0
    assert "OK" in capsys.readouterr().out
