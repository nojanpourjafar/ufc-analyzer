import json
from pathlib import Path

import pytest

from scripts import ufc_feedback as feedback
from scripts.ufc_fightvision import main
from ufc_analyzer.vision.dataset import INDEX, file_hash, split


def test_export(tmp_path, monkeypatch):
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
        with pytest.raises(SystemExit):
            main(["export", fight, "--out", str(out)])
        assert not out.exists()
    sha = file_hash(INDEX.parent / "0.mp4")
    for t, key, source in [(11, "p", "person"), (22, "p", "person"), (26, "1", "person"), (31, "p", "model")]:
        feedback.mark("0", "0.mp4", t, key, sha256=sha, fighter="A", source=source)
    main(["export", "0", "--out", str(out)])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["label"], r["start"], r["end"]) for r in rows] == [("possible", 10, 11), ("attempt", 25, 26)]
    with pytest.raises(SystemExit):
        main(["export", "0", "--out", str(out)])
