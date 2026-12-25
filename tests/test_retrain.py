"""Run the real CLIs in a scratch project so their fixed data paths stay private."""

import json
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from scripts.ufc_feedback import grid
from scripts.ufc_windows import audit_labels, load_all
from ufc_analyzer.vision import exits, pipeline
from ufc_analyzer.vision.dataset import INDEX, file_hash
from ufc_analyzer.vision.pose import DEFAULT_MODEL

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copytree(ROOT / "scripts", "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    for folder in ("ufc_analyzer", "dashboard"):
        Path(folder).symlink_to(ROOT / folder)

    def invoke(*args, code=0):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "scripts.ufc_retrain", *args],
            check=False,
            capture_output=True,
            text=True,
        )
        output = result.stdout + result.stderr
        assert result.returncode == code, output
        return output

    return invoke


def test_dry_run_and_first_error(run):
    plan = run("--dry-run")
    assert len(plan.splitlines()) == 6
    for name in ("audit.json", "contact.jsonl", "index.json", "position", "windows", "danger", "proof"):
        assert name in plan
    assert not Path("data").exists()
    error = run(code=1)
    assert len(error.splitlines()) == 1
    assert "FAILED" in error and "audit.json" in error and "-m scripts.ufc_label_status" in error


def pilot():
    INDEX.parent.mkdir(parents=True)
    DEFAULT_MODEL.parent.mkdir(parents=True)
    DEFAULT_MODEL.write_bytes(b"synthetic cache key")
    items, audit, labels, exits = [], [], [], []
    plays = [{"type": {"text": "Round Start"}, "clock": {"value": 300}}] + [
        {"type": {"text": "Submission Attempt"}, "period": {"number": 1}, "clock": {"value": t}}
        for t in range(260, 0, -45)
    ]
    with closing(sqlite3.connect("data/archive.sqlite")) as db, db:
        db.execute("create table fights (id, day, a, b, plays)")
        for fight in "abcde":
            db.execute("insert into fights values (?, '2025-01-01', 'A', 'B', ?)", (fight, json.dumps(plays)))
            video = INDEX.parent / f"{fight}.mp4"
            video.write_text(fight)
            boxes = [[10, 20, 80, 160], [300, 20, 80, 160]]
            item = {
                "path": video.name,
                "fight_id": fight,
                "date": "2025-01-01",
                "athlete_ids": [fight + "1", fight + "2"],
                "source": "test",
                "license": "test",
                "start_offset": 0,
                "live": [[0, 300]],
                "boxes": boxes,
                "sha256": file_hash(video),
            }
            items.append(item)
            cache, key, _ = pipeline._cache(
                item["sha256"], DEFAULT_MODEL, None, boxes, live=item["live"], boxes_at=3
            )
            rows = np.zeros(297, pipeline.POSE_ROW)
            rows["t"] = np.arange(3, 300)
            rows["boxes"][1::2] = boxes
            rows["confidence"][1::2] = 1
            rows["identity"][::2] = (0, 1)
            rows["contact"][::2] = (10, 20, 200, 100)
            pipeline._save_cache(cache, key, rows)
            for i, w in enumerate(grid([item])[:60]):
                if i < 40:
                    audit.append(w)
                labels.append(
                    w
                    | {
                        "key": w["id"],
                        "window": w["id"],
                        "source": "person",
                        "origin": "audit" if i < 40 else "proposal",
                        "position": ("ground", "clinch")[i % 2],
                        "control": ("A", "B")[i % 2],
                    }
                )
            exits.extend({"fight": fight, "exit_id": i, "outcome": "ok"} for i in range(20))
    INDEX.write_text(json.dumps(items))
    folder = Path("data/labels")
    folder.mkdir()
    (folder / "audit.json").write_text(json.dumps({"windows": audit, "repeats": []}))
    (folder / "contact.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labels))
    (folder / "exits.json").write_text(json.dumps(exits))


def test_retrain_both_holdouts_through_static_proof(run):
    pilot()
    output = run()
    assert len(output.splitlines()) == 6
    assert "200/200" in output and "5 current" in output
    model = next(Path("data/models/position").glob("*/report.json"))
    report = json.loads(model.read_text())
    assert set(report["protocols"]) == {"fight", "fighter"}
    # The saved answers name no footage or tracker version, so none of the 100 can count.
    assert report["g1_identity"]["exits"] == 0 and report["g1_identity"]["verdict"] == "unresolved"
    trained = {
        p.parent.name: json.loads(p.read_text())["config"]["training_fights"]
        for p in model.parent.glob("folds/*/model.json")
    }
    assert set(trained) == set("abcde") and all(fight not in fights for fight, fights in trained.items())
    feed = Path("data/danger/windows.jsonl").read_text().splitlines()
    assert len(feed) == 500 and all("position_probs" in json.loads(row) for row in feed)
    danger = json.loads(Path("data/danger/report.json").read_text())
    assert danger["attempts_total"] == 30
    assert set(danger["g3"]) == {"fight", "fighter"}
    assert all(r["verdict"] != "insufficient" for r in danger["g3"].values())
    assert Path("data/proof/proof.html").is_file()
    assert "G3" in Path("data/proof/proof.data.js").read_text()


def test_withheld_stops_before_export_even_with_old_model(run):
    pilot()
    labels = Path("data/labels/contact.jsonl")
    labels.write_text(labels.read_text().splitlines()[0])
    old = Path("data/models/position/old")
    old.mkdir(parents=True)
    (old / "report.json").write_text("{}")
    output = run()
    assert "WITHHELD" in output and "audit contacts: 1 " in output and "FAILED" not in output
    assert not Path("data/windows").exists()


def test_missing_cache_rebuild_fails_before_training(run):
    pytest.importorskip("cv2")
    pilot()
    DEFAULT_MODEL.unlink()
    assert "end2end.onnx" in run("--dry-run")
    error = run(code=1)
    assert "FAILED" in error and "-m scripts.ufc_fightvision cache a" in error and "end2end.onnx" in error
    assert not Path("data/labels/backups").exists()


def test_empty_frozen_audit_cannot_score(run):
    pilot()
    Path("data/labels/audit.json").write_text('{"windows":[],"repeats":[]}')
    output = run()
    assert "WITHHELD" in output and "empty" in output
    assert not Path("data/models/position").exists()


def test_no_covered_fights_still_writes_proof(run):
    pilot()
    Path("data/archive.sqlite").unlink()
    output = run()
    assert "G3 WITHHELD" in output and "trained heads none" in output
    assert Path("data/proof/proof.html").is_file()


def test_frozen_window_logged_as_a_proposal_never_trains(run):
    pilot()
    audit = Path("data/labels/audit.json")
    frozen = json.loads(audit.read_text())
    rows = [json.loads(r) for r in Path("data/labels/contact.jsonl").read_text().splitlines()]
    clash = next(r for r in rows if r["origin"] == "proposal")
    frozen["windows"].append({k: clash[k] for k in ("id", "fight", "t0", "t1", "sha256")})
    audit.write_text(json.dumps(frozen))
    labels, _, _ = audit_labels("data/labels/contact.jsonl", {r["fight"]: r["sha256"] for r in rows})
    assert len(labels) == len(rows) - 1 and clash["key"] not in {r["key"] for r in labels}


def test_no_exit_checks_withholds_replay(run):
    from ufc_analyzer.vision.stages import position_model

    pilot()
    Path("data/labels/exits.json").unlink()
    assert "G1" in run()
    with pytest.raises(ValueError, match="G1 identity"):
        position_model(Path("data"))


def test_only_frozen_audit_answers_count(run):
    pilot()
    audit = Path("data/labels/audit.json")
    frozen = json.loads(audit.read_text())
    frozen["windows"].pop()
    audit.write_text(json.dumps(frozen))
    output = run()
    assert "WITHHELD" in output and "audit contacts: 199 " in output
    assert not Path("data/danger/windows.jsonl").exists()


def test_finished_pilot_replaces_missing_counts(run):
    pilot()
    labels = Path("data/labels/contact.jsonl")
    rows = list(map(json.loads, labels.read_text().splitlines()))
    labels.write_text(json.dumps(rows[0]))
    assert "WITHHELD" in run()

    plan = exits.exit_plan(load_all(INDEX))
    answers = [
        {k: r[k] for k in exits.FIELDS} | {"id": f"{i:032x}", "outcome": "ok"}
        for i, r in enumerate(list(plan.values())[:100])
    ]
    Path("data/labels/exits.json").write_text(json.dumps(answers))
    for i, row in enumerate(rows):
        row["submission"] = i % 60 < 46  # 200 audit positives and 30 usable proposals
    labels.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert "trained heads" in run()
    report = json.loads(next(Path("data/models/position").glob("*/report.json")).read_text())
    assert report["g1_identity"] == {"exits": 100, "swaps": 0, "lost": 0, "verdict": "pass"}
    danger = json.loads(Path("data/danger/report.json").read_text())
    assert danger["label_counts"]["person/possible"] == 30
    assert "possible" in danger["trained_heads"]
    assert "audit contacts: 1 over" not in Path("data/proof/proof.data.js").read_text()
