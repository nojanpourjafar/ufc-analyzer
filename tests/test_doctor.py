import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from scripts import ufc_doctor
from ufc_analyzer.vision import pipeline
from ufc_analyzer.vision.dataset import file_hash

BOXES, LIVE = [[1, 2, 3, 4], [5, 6, 7, 8]], [[0, 10]]
MODEL_PATH = "models/rtmo-s/end2end.onnx"


def tree(tmp_path, cache=True):
    (tmp_path / "videos").mkdir()
    (tmp_path / "pose").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "videos" / "index.json").write_text(
        json.dumps(
            [{"fight_id": "f1", "path": "f1.mp4", "boxes": BOXES, "live": LIVE}]
        )  # no sha256, as in the raw index
    )
    video = tmp_path / "videos" / "f1.mp4"
    video.write_bytes(b"not really a video")
    model = tmp_path / MODEL_PATH
    model.parent.mkdir(parents=True)
    model.write_bytes(b"stand-in model")
    if cache:  # filed under the content hash, exactly where the page looks
        name, key, _ = pipeline._cache(file_hash(video), model, None, BOXES, live=LIVE, boxes_at=3)
        np.savez(tmp_path / "pose" / name.name, key=key, rows=np.zeros(1, dtype=pipeline.POSE_ROW))
    with closing(sqlite3.connect(tmp_path / "archive.sqlite")) as db:
        db.execute("create table markets(ticker text primary key,archive integer,metadata text)")
        db.executemany(
            "insert into markets values(?,?,?)", [("KXUFCFIGHT-X-A", 1, "{}"), ("KXUFCMOV-X-A", 1, "{}")]
        )
        db.commit()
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


@pytest.mark.parametrize("cwd_cache", [False, True], ids=["no-cwd-model", "broken-cwd-cache"])
def test_cli_reads_only_selected_pose_cache(tmp_path, monkeypatch, capsys, cwd_cache):
    data = tmp_path / "selected"
    data.mkdir()
    tree(data)
    (cache,) = (data / "pose").glob("*.npz")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UFC_DATA_DIR", "data")
    model = tmp_path / "data" / MODEL_PATH
    if cwd_cache:
        model.parent.mkdir(parents=True)
        model.write_bytes((data / MODEL_PATH).read_bytes())
        decoy = tmp_path / "data" / "pose" / cache.name
        decoy.parent.mkdir()
        decoy.write_bytes(b"broken zip")
    opened = []
    load = np.load

    def record_load(path, *args, **kwargs):
        opened.append(path)
        return load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", record_load)
    ufc_doctor.main(["--data", str(data), "--json"])
    rows = json.loads(capsys.readouterr().out)
    assert by(rows, "pose f1")["status"] == "OK"
    assert opened == [cache]


@pytest.mark.parametrize("shape, dtype", [(1, float), ((1, 1), pipeline.POSE_ROW), (0, pipeline.POSE_ROW)])
def test_pose_cache_with_invalid_rows_warns(tmp_path, shape, dtype):
    tree(tmp_path)
    (cache,) = (tmp_path / "pose").glob("*.npz")
    with np.load(cache, allow_pickle=False) as npz:
        key = npz["key"].item()
    np.savez(cache, key=key, rows=np.zeros(shape, dtype=dtype))
    assert by(ufc_doctor.run(tmp_path), "pose f1")["status"] == "WARN"


def test_empty_tree_fails_and_exit_code(tmp_path, capsys):
    assert ufc_doctor.main(["--data", str(tmp_path), "--json"]) == 1
    rows = json.loads(capsys.readouterr().out)
    assert by(rows, "archive")["status"] == "FAIL"


def test_exit_zero_without_fail(tmp_path, capsys, monkeypatch):
    tree(tmp_path)
    monkeypatch.setattr(ufc_doctor, "check_models", lambda data: iter(()))
    assert ufc_doctor.main(["--data", str(tmp_path)]) == 0
    assert "OK" in capsys.readouterr().out


def test_clean_clone_private_gaps_warn_and_exit_zero(tmp_path, capsys):
    tree(tmp_path)
    (tmp_path / MODEL_PATH).unlink()
    (tmp_path / "videos" / "index.json").unlink()
    assert ufc_doctor.main(["--data", str(tmp_path), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert by(rows, "model rtmo-s")["status"] == "WARN"
    assert "needs your own footage/model" in by(rows, "model rtmo-s")["detail"]
    assert "needs your own footage/model" in by(rows, "pose caches")["detail"]
    assert not any(r["status"] == "FAIL" for r in rows)
