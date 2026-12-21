import json
from pathlib import Path

import pytest

from scripts import ufc_feedback as feedback
from scripts.ufc_fightvision import main
from ufc_analyzer.vision.dataset import INDEX, file_hash, split


def test_export(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    INDEX.parent.mkdir(parents=True)
    entries = []
    for i, year in enumerate([2024, 2025, 2026, 2023]):
        path = INDEX.parent / f"{i}.mp4"
        path.write_bytes(str(i).encode())
        entries.append(
            {
                "fight_id": str(i),
                "date": f"{year}-01-01",
                "path": path.name,
                "athlete_ids": ["A", "B"],
                "source": "test",
                "license": "test",
                "start_offset": 10,
                "live": [[10, 20], [25, 40]],
            }
        )
    INDEX.write_text(json.dumps(entries[:3]))
    split(INDEX)
    INDEX.write_text(json.dumps(entries))
    out = Path("windows.jsonl")
    for fight in ["1", "2", "3", "unknown"]:
        with pytest.raises(SystemExit, match="^2$"):
            main(["export", fight, "--out", str(out)])
        assert "error: Fight outside the training split" in capsys.readouterr().err
        assert not out.exists()
    sha = file_hash(INDEX.parent / "0.mp4")
    for t, key, source in [(11, "p", "person"), (22, "p", "person"), (26, "1", "person"), (31, "p", "model")]:
        feedback.mark("0", "0.mp4", t, key, sha256=sha, fighter="A", source=source)
    main(["export", "0", "--out", str(out)])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["label"], r["start"], r["end"]) for r in rows] == [("possible", 10, 11), ("attempt", 25, 26)]
    with pytest.raises(SystemExit, match="^2$"):
        main(["export", "0", "--out", str(out)])
    error = capsys.readouterr().err
    assert "File exists" in error and "'windows.jsonl'" in error


def test_review_clock_skips_pause_and_break():
    from scripts.ufc_fightvision import review_moments

    item = {"fight_id": "f", "path": "v.mp4", "sha256": "hash", "live": [[10, 250], [320, 380], [400, 420]]}
    plays = [
        {"type": {"text": kind}, "period": {"number": n}, "clock": {"value": clock}}
        for kind, n, clock in [
            ("Submission Attempt", 1, 60),
            ("Takedown", 2, 299),
            ("Knockdown", 2, 280),
            ("Walkout", 1, 300),
            ("Takedown", 1, None),
        ]
    ]
    rows = list(review_moments(item, plays))
    assert [row["t"] for row in rows] == [320, 401]
    assert all(row["source"] == "play-by-play" and "label" not in row for row in rows)


def test_refresh_queue_after_clock_correction(tmp_path, monkeypatch):
    import sqlite3

    from scripts import ufc_fightvision as vision

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(feedback, "ROOT", Path("data"))
    Path("data").mkdir()
    db = sqlite3.connect("data/archive.sqlite")
    db.execute("CREATE TABLE fights(id,plays)")
    play = {"type": {"text": "Knockdown"}, "period": {"number": 1}, "clock": {"value": 290}}
    db.execute("INSERT INTO fights VALUES (?,?)", ("event/competitions/f", json.dumps([play])))
    db.commit()
    db.close()
    item = {"fight_id": "f", "path": "v.mp4", "sha256": "hash", "live": [[10, 80]], "date": "2025-01-01"}
    monkeypatch.setattr(vision, "load_index", lambda index: [item])
    vision.queue_plays()
    item["live"] = [[12, 82]]
    vision.queue_plays()
    assert [q["t"] for q in feedback.read("review_queue.json", [])] == [22]


def test_pilot_training_requires_separate_held_out_fight(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    INDEX.parent.mkdir(parents=True)
    entries = []
    for year in ("2025", "2026"):
        video = INDEX.parent / f"{year}.mp4"
        video.write_bytes(year.encode())
        entries.append(
            {
                "fight_id": year,
                "path": video.name,
                "athlete_ids": ["a", "b"],
                "date": f"{year}-01-01",
                "start_offset": 0,
                "source": "test",
                "license": "test",
                "live": [[0, 100]],
            }
        )
        feedback.mark(year, video.name, 20, "p", fighter="A", sha256=file_hash(video))
    INDEX.write_text(json.dumps(entries))
    out = Path("pilot.jsonl")
    for holdout in ("2026", "unknown"):
        with pytest.raises(SystemExit, match="^2$"):
            main(["export", "2026", "--pilot-holdout", holdout, "--out", str(out)])
        assert "error: Pilot requires two distinct indexed fights" in capsys.readouterr().err
        assert not out.exists()
    main(["export", "2026", "--pilot-holdout", "2025", "--out", str(out)])
    row = json.loads(out.read_text())
    assert row["fight"] == "2026" and row["pilot_holdout"] == "2025"
    assert not INDEX.with_suffix(".split.json").exists()

    split(INDEX, freeze=True)
    with pytest.raises(SystemExit, match="^2$"):
        main(["export", "2026", "--pilot-holdout", "2025", "--out", "frozen.jsonl"])
    assert "error: Pilot exports are disabled after the split is frozen" in capsys.readouterr().err
    assert not Path("frozen.jsonl").exists()
