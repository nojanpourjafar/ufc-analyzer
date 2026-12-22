import json
import os
import shutil

import pytest

from scripts import ufc_census, ufc_reproduce, ufc_train_position, ufc_windows
from ufc_analyzer.vision import dataset

HASH = "a" * 64


def boom(*_):
    raise OSError("crash mid-write")


def entry(fight, path="v.mp4"):
    return {
        "fight_id": fight,
        "path": path,
        "athlete_ids": ["a", "b"],
        "source": "s",
        "license": "s",
        "date": "2024-01-01",
        "start_offset": 0,
        "live": [[0, 6]],
        "boxes": [1, 1, 2, 2, 3, 3, 4, 4],
    }


def make_index(tmp_path, *fights):
    for n, f in enumerate(fights):
        (tmp_path / f"{n}.mp4").write_bytes(b"video%d" % n)
    path = tmp_path / "index.json"
    path.write_text(json.dumps([entry(f, f"{n}.mp4") for n, f in enumerate(fights)]))
    return path


def stub_windows(monkeypatch):
    monkeypatch.setattr(ufc_windows, "load_tracks", lambda item, pose=None: object())
    monkeypatch.setattr(
        ufc_windows,
        "fight_rows",
        lambda item, tracks, labels=(), model=None: [
            {"fight": item["fight_id"], "round": 1, "t1": 3.0, "has_data": True, "n": len(labels)}
        ],
    )


def run_windows(tmp_path, *extra):
    labels = tmp_path / "labels.jsonl"
    labels.touch()
    return ufc_windows.main(
        [
            "--index",
            str(tmp_path / "index.json"),
            "--labels",
            str(labels),
            "--out",
            str(tmp_path / "o"),
            *extra,
        ]
    )


def test_census_write_survives_a_crash(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/census.json").write_text("old")
    index = make_index(tmp_path, "f")
    monkeypatch.setattr(ufc_census, "INDEX", index)
    monkeypatch.setattr(ufc_census, "PoseTracker", lambda *a: None)
    monkeypatch.setattr(ufc_census, "frames", lambda item: [])
    monkeypatch.setattr(ufc_census, "census", lambda *a: {"ok": 1})
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="crash mid-write"):
        ufc_census.main([])
    assert (tmp_path / "data/census.json").read_text() == "old"
    assert [p.name for p in (tmp_path / "data").iterdir()] == ["census.json"]


def test_windows_write_survives_a_crash(tmp_path, monkeypatch):
    make_index(tmp_path, "f")
    stub_windows(monkeypatch)
    (tmp_path / "o/windows").mkdir(parents=True)
    (tmp_path / "o/windows/f.jsonl").write_text("old")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="crash mid-write"):
        run_windows(tmp_path)
    assert (tmp_path / "o/windows/f.jsonl").read_text() == "old"


def test_train_report_survives_a_crash(tmp_path, monkeypatch):
    out = tmp_path / "m"
    out.mkdir()
    (out / "pilot.json").write_text("old")
    index = make_index(tmp_path, "f")
    (tmp_path / "labels.jsonl").touch()
    monkeypatch.setattr(ufc_train_position, "load_all", lambda i: {"f": None})
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="crash mid-write"):
        ufc_train_position.main(
            ["--videos", str(index), "--labels", str(tmp_path / "labels.jsonl"), "--out", str(out)]
        )
    assert (out / "pilot.json").read_text() == "old"


def test_one_fight_run_keeps_the_other_fights_in_the_danger_feed(tmp_path, monkeypatch):
    make_index(tmp_path, "f", "g")
    stub_windows(monkeypatch)
    monkeypatch.setattr(ufc_windows.PositionModel, "load", staticmethod(lambda p: None))
    for fight in ("f", "g"):
        (tmp_path / "model/folds" / fight).mkdir(parents=True)
        (tmp_path / "model/folds" / fight / "model.json").touch()
    assert run_windows(tmp_path, "--model", str(tmp_path / "model")) == 0
    assert run_windows(tmp_path, "--model", str(tmp_path / "model"), "--fight", "g") == 0
    rows = [json.loads(x) for x in (tmp_path / "o/danger/windows.jsonl").read_text().splitlines()]
    assert sorted(r["fight"] for r in rows) == ["f", "g"]


def test_fight_ids_cannot_be_paths(tmp_path):
    for bad in ("../labels/contact", "/etc/x", "a/b", ".."):
        index = make_index(tmp_path, bad)
        with pytest.raises(ValueError, match="plain name"):
            dataset.load_index(index)


def test_export_leaves_the_label_file_alone(tmp_path):
    labels = tmp_path / "o/labels/contact.jsonl"
    labels.parent.mkdir(parents=True)
    labels.write_bytes(b"precious")
    make_index(tmp_path, "../labels/contact")
    with pytest.raises(SystemExit, match="Fight id must be a plain name, not a path"):
        run_windows(tmp_path)
    assert labels.read_bytes() == b"precious"


def test_labels_from_replaced_footage_are_skipped():
    old = {"fight": "f", "sha256": "old", "t0": 0, "t1": 3}
    ok = {"fight": "f", "sha256": "new", "t0": 3, "t1": 6}
    legacy = {"fight": "f", "t0": 6, "t1": 9}
    kept, skipped = ufc_windows.current_labels([old, ok, legacy], {"f": "new"})
    assert kept == [ok, legacy] and skipped == 1


def test_training_ignores_labels_from_replaced_footage(tmp_path, monkeypatch, capsys):
    index = make_index(tmp_path, "f")
    label = {"id": "1", "key": "w", "fight": "f", "sha256": "stale", "t0": 0, "t1": 3, "origin": "proposal",
             "position": "clinch", "control": "none", "source": "person", "blind": False}  # fmt: skip
    (tmp_path / "labels.jsonl").write_text(json.dumps(label))
    tracks = ufc_windows.Tracked({"f": None})
    tracks.shas = {"f": "current"}
    monkeypatch.setattr(ufc_train_position, "load_all", lambda i: tracks)
    ufc_train_position.main(
        ["--videos", str(index), "--labels", str(tmp_path / "labels.jsonl"), "--out", str(tmp_path / "m")]
    )
    out = capsys.readouterr().out
    assert "skipped 1 labels" in out and (json.loads((tmp_path / "m/pilot.json").read_text())["labels"]) == 0


def test_interrupted_backup_does_not_block_the_day(tmp_path, monkeypatch):
    labels = tmp_path / "contact.jsonl"
    labels.write_text("rows")
    real = shutil.copyfileobj

    def die(*a):
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copyfileobj", die)
    with pytest.raises(OSError, match="disk full"):
        ufc_train_position.backup(labels)
    assert list((tmp_path / "backups").iterdir()) == []
    monkeypatch.setattr(shutil, "copyfileobj", real)
    ufc_train_position.backup(labels)
    (copy,) = (tmp_path / "backups").iterdir()
    assert copy.read_text() == "rows"


def test_reproduction_copies_labels_instead_of_linking(tmp_path):
    real = tmp_path / "data"
    (real / "labels").mkdir(parents=True)
    (real / "labels/contact.jsonl").write_text("rows")
    (real / "other").mkdir()
    (tmp_path / "tree").mkdir()
    ufc_reproduce.link_data(real, tmp_path / "tree/data", ufc_reproduce.REPORTS["position"]["copied"])
    assert not (tmp_path / "tree/data/labels").is_symlink()
    (tmp_path / "tree/data/labels/backups").mkdir()
    assert sorted(p.name for p in (real / "labels").iterdir()) == ["contact.jsonl"]


def test_reproduce_and_backtest_create_a_missing_out_folder(tmp_path):
    import pandas as pd

    from scripts.ufc_backtest import report_intervals

    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2010-01-02"]),
            "event": ["A"],
            "result": [1],
            "p_model": [0.5],
            "p_elo": [0.25],
        }
    )
    path = tmp_path / "new/reports/x.json"
    report_intervals(fights, fights.iloc[:0], path)
    assert path.exists()


def test_training_reports_a_wrong_shape_index_in_one_line(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    for body in ("[]", "{}", "[1]"):
        index = tmp_path / "index.json"
        index.write_text(body)
        done = subprocess.run(
            [sys.executable, "-m", "scripts.ufc_train_position", "--videos", str(index), "--labels", str(tmp_path / "l.jsonl"), "--out", str(tmp_path / "m")],
            cwd=repo, capture_output=True, text=True, check=False,
        )  # fmt: skip
        assert done.returncode != 0 and "Traceback" not in done.stderr, done.stderr[-300:]
        assert "not a valid footage index" in done.stderr


@pytest.mark.parametrize("stale_last", [False, True])
def test_export_selects_latest_matching_survivor(tmp_path, monkeypatch, stale_last):
    index = make_index(tmp_path, "f")
    sha = dataset.load_index(index)[0]["sha256"]
    row = {
        "id": "1",
        "key": "f:0",
        "fight": "f",
        "sha256": sha,
        "t0": 0,
        "t1": 3,
        "origin": "audit",
        "position": "ground",
        "control": "A",
        "source": "person",
    }
    stale = dict(row, id="2", sha256="old", position="back")
    current = dict(row, id="3", position="clinch")
    rows = [row, current, stale] if stale_last else [stale, row, current]
    rows.extend([dict(row, id="4"), {"id": "5", "undo": "4"}])
    (tmp_path / "labels.jsonl").write_text("\n".join(map(json.dumps, rows)))

    monkeypatch.setattr(ufc_windows, "load_tracks", lambda item, pose: [])
    assert run_windows(tmp_path) == 0
    first = json.loads((tmp_path / "o/windows/f.jsonl").read_text().splitlines()[0])
    assert first.get("position") == "clinch"


def test_unknown_requested_fight_preserves_feed(tmp_path, capsys):
    make_index(tmp_path, "f")
    feed = tmp_path / "o/danger/windows.jsonl"
    feed.parent.mkdir(parents=True)
    feed.write_bytes(b'{"fight":"gone","t":1}\n{"fight":"gone","t":2}\n')
    before = feed.read_bytes()
    code = run_windows(tmp_path, "--model", str(tmp_path / "model"), "--fight", "gone")
    assert (code, feed.read_bytes()) == (1, before)
    assert "gone" in capsys.readouterr().out


def test_overlapping_backups_publish_only_once(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    labels = tmp_path / "contact.jsonl"
    labels.write_text("one\n")
    waiting, published = Event(), Event()
    replace = os.replace
    publications = []

    def publish(src, dst):
        if not waiting.is_set():
            waiting.set()
            published.wait(0.5)
        replace(src, dst)
        publications.append(dst)
        published.set()

    monkeypatch.setattr(os, "replace", publish)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(ufc_train_position.backup, labels)
        assert waiting.wait(5)
        second = pool.submit(ufc_train_position.backup, labels)
        first.result(timeout=5)
        second.result(timeout=5)
    assert len(publications) == 1


def test_matching_proposal_cannot_replace_lost_audit(tmp_path):
    path = tmp_path / "contact.jsonl"
    audit = {
        "id": "1",
        "key": "f:0",
        "fight": "f",
        "sha256": "old",
        "t0": 0,
        "t1": 3,
        "origin": "audit",
        "position": "ground",
        "control": "A",
        "source": "person",
    }
    new = dict(audit, id="2", sha256="new")
    for origin, lost in [("audit", []), ("proposal", ["f"])]:
        current = dict(new, origin=origin)
        path.write_text("\n".join(map(json.dumps, [current, audit])))
        assert ufc_windows.indexed_labels(path, {"f": "new"}) == ([current], lost)


@pytest.mark.parametrize("fight", ["f", "missing"])
def test_incomplete_frozen_audit_preserves_danger_feed(tmp_path, monkeypatch, fight):
    make_index(tmp_path, "f")
    stub_windows(monkeypatch)
    (tmp_path / "audit.json").write_text(json.dumps({"windows": [{"fight": fight, "sha256": "old"}]}))
    feed = tmp_path / "o/danger/windows.jsonl"
    feed.parent.mkdir(parents=True)
    feed.write_text('{"fight":"f","t":1}\n')
    assert run_windows(tmp_path, "--model", str(tmp_path / "model")) == 1
    assert feed.read_text() == '{"fight":"f","t":1}\n'
