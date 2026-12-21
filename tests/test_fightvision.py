"""Offline checks for the fight vision skeleton."""

import json
from dataclasses import fields

import numpy as np
import pytest

from scripts.ufc_fightvision import main
from ufc_analyzer.vision.dataset import split
from ufc_analyzer.vision.pipeline import run
from ufc_analyzer.vision.stages import DangerModel, Perceiver, StateModel
from ufc_analyzer.vision.types import Body, Danger, FightState, Frame, Perception, Tracks


@pytest.mark.parametrize("cut", [True, False])
def test_clip(tmp_path, capsys, cut):
    cv2 = pytest.importorskip("cv2")
    video = tmp_path / "motion.avi"
    out = tmp_path / "motion.jsonl"
    boxes = [[12, 24, 32, 40], [110, 24, 32, 40]]
    patches = np.random.default_rng(7).integers(0, 256, (2, 40, 32, 3), dtype=np.uint8)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 96))
    assert writer.isOpened()
    try:
        for i in range(8):
            image = np.full((96, 160, 3), 160 if cut and i >= 4 else 0, np.uint8)
            if i != 4:
                image[24:64, 12 + i : 44 + i] = patches[0]
                image[24:64, 110 - i : 142 - i] = patches[1]
            writer.write(image)
    finally:
        writer.release()

    main(["run", str(video), "--boxes", *map(str, boxes[0] + boxes[1]), "--fps", "5", "--out", str(out)])
    output = capsys.readouterr().out
    assert "untrained" in output and "4 processed" in output and "4 dropped" in output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["t"] for r in rows] == [0, 0.2, 0.4, 0.6]
    assert rows[1]["tracks"]["bodies"][0]["box"][0] == pytest.approx(14, abs=0.5)
    assert [r["tracks"]["cut"] for r in rows] == [False, False, cut, False]
    for r in rows[2:]:
        assert all(b["status"] == "lost" and b["box"] is None for b in r["tracks"]["bodies"])
    swapped = list(run(video, boxes[::-1], fps=5))
    for r, s in zip(rows, swapped, strict=True):
        assert r["processed_fps"] > 0
        assert set(r["stage_ms"]) == {"tracker", "perceiver", "danger", "state"}
        assert min(r["stage_ms"].values()) >= 0
        assert r["perception"]["position"] == "unknown" and r["danger"]["finish"] is None
        assert not r["state"]["trained"] and r["state"]["momentum"] is None
        assert r["state"]["win"] == [0.5, 0.5]
        assert r["tracks"]["bodies"] == json.loads(json.dumps(s["tracks"]["bodies"][::-1]))
        assert r["perception"]["actions"] == list(s["perception"]["actions"][::-1])
        assert r["state"]["win"] == list(s["state"]["win"][::-1])


def test_momentum_uses_active_seconds_across_rounds():
    model = StateModel()

    def momentum(t, number, clock):
        frame = Frame(t, np.zeros((1, 1, 3), np.uint8), number, clock)
        lost = Body("lost", None, None, 0.0)
        tracks = Tracks(t, (lost, lost), False)
        perception = Perceiver().update(frame, tracks)
        danger = DangerModel().update(tracks, perception)
        return model.update(frame, perception, danger).momentum

    assert momentum(0, 1, 250) is None
    assert momentum(110, 2, 0) is None
    assert momentum(120, 2, 10) == 0


def test_model_records_exclude_external_signals():
    for record in (Frame, Body, Tracks, Perception, Danger, FightState):
        for field in fields(record):
            assert not any(
                word in field.name.lower() for word in ("odds", "price", "name", "crowd", "commentary")
            )


@pytest.fixture
def index(tmp_path):
    entries = []
    for year, athlete in [(2026, "c"), (2024, "b"), (2025, "c")]:
        path = tmp_path / f"{year}.avi"
        path.write_bytes(str(year).encode())
        entries.append(
            {
                "path": path.name,
                "fight_id": str(year),
                "date": f"{year}-01-01",
                "athlete_ids": ["a", athlete],
                "start_offset": 0,
                "source": "fixture",
                "license": "owned",
            }
        )
    index = tmp_path / "index.json"
    index.write_text(json.dumps(entries))
    return index


def test_split_lock(index, capsys):
    main(["split", str(index)])
    assert "2026 retrospective" in capsys.readouterr().out
    result = split(index)
    assert [result[k] for k in ("train", "validation", "test")] == [["2024"], ["2025"], ["2026"]]
    assert result["unseen_test_fighters"] == ["c"]
    lock = index.with_suffix(".split.json")
    lock.write_text(json.dumps(dict(result, train=["2026"])))
    with pytest.raises(ValueError, match="changed"):
        split(index)


def test_changed_footage(index):
    split(index)
    (index.parent / "2025.avi").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        split(index)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("fight_id", "2024", "Duplicate fight: 2024"),
        ("date", "2027-01-01", "2027 and later fights are sealed: 2026"),
        ("athlete_ids", ["a", "a"], "Expected two distinct athlete IDs: 2026"),
        ("start_offset", -1, "Invalid start offset: 2026"),
        ("license", "", "Invalid footage metadata at entry 0"),
        ("source", None, "Invalid footage metadata at entry 0"),
        ("path", "missing", "Missing or empty video"),
    ],
)
def test_bad_index(index, field, value, error):
    entries = json.loads(index.read_text())
    entries[0][field] = value
    index.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match=error):
        split(index)
    if field == "date":
        assert split(index, unseal=True)["test"] == ["2026"]


def test_duplicate_bytes(index):
    (index.parent / "2025.avi").write_bytes(b"2024")
    with pytest.raises(ValueError, match="Duplicate video"):
        split(index)


def test_growth_and_freeze(index):
    original = split(index)
    entries = json.loads(index.read_text())
    (index.parent / "new.avi").write_bytes(b"new")
    entries.append(dict(entries[0], fight_id="early", date="2020-03-01", path="new.avi"))
    index.write_text(json.dumps(entries))
    grown = split(index)
    assert grown["train"] == ["early", "2024"]
    assert grown["validation"] == original["validation"] and grown["test"] == original["test"]
    entries[0]["date"] = "2024-04-01"
    index.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="changed"):
        split(index)
    entries[0]["date"] = "2026-01-01"
    index.write_text(json.dumps(entries))
    main(["freeze", str(index)])
    assert split(index)["frozen"]
    (index.parent / "late.avi").write_bytes(b"late")
    entries.append(dict(entries[0], fight_id="late", path="late.avi"))
    index.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="frozen"):
        split(index)
    lock = index.with_suffix(".split.json")
    lock.write_text(json.dumps(dict(json.loads(lock.read_text()), frozen=False)))
    with pytest.raises(ValueError, match="changed"):
        split(index)


def test_cli_rejects_reencoded_bout_before_split(index, capsys):
    entries = json.loads(index.read_text())
    entries[2].update(date=entries[0]["date"], athlete_ids=entries[0]["athlete_ids"][::-1])
    index.write_text(json.dumps(entries))
    for command in ("split", "freeze"):
        with pytest.raises(SystemExit, match="^2$"):
            main([command, str(index)])
        assert "Duplicate bout" in capsys.readouterr().err
        assert not index.with_suffix(".split.json").exists()
