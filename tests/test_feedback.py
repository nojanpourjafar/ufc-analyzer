"""Synthetic visual inputs exercise the pipeline only, never prediction quality."""

import json

import numpy as np
import pytest

from scripts import ufc_feedback as feedback
from ufc_analyzer.vision.dataset import load_index


@pytest.fixture(autouse=True)
def private(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    (tmp_path / "videos").mkdir()


def test_keyboard_and_queue(tmp_path):
    mark = feedback.mark
    mark("f", "a.mp4", 1.2, "p")
    mark("other", "a.mp4", 1.3, "f")
    assert mark("f", "a.mp4", 2, "a")["t"] == 1.2
    typed = mark("f", "a.mp4", 3, "2")
    assert typed["type"] == "guillotine"
    assert mark("f", "a.mp4", 3.2, "b")["fighter"] == "B"
    (tmp_path / "review_queue.json").write_text(json.dumps([{"fight": "f", "video": "a.mp4", "t": 7}]))
    assert not feedback.queue("f", "a.mp4")
    assert mark("f", "a.mp4", 4, "u", target=typed["id"])["label"] == "undo"
    assert feedback.queue("f", "a.mp4")[0]["t"] == 7
    assert feedback.marks("f", "a.mp4")[0]["fighter"] == "A"
    assert feedback.marks("other", "a.mp4")[0]["label"] == "false alarm"
    with pytest.raises(ValueError, match="invalid feedback"):
        mark("f", "a.mp4", float("nan"), "p")
    with pytest.raises(ValueError, match="invalid feedback"):
        mark("f", "../a.mp4", 1, "p")


def test_duplicate_fight_content_and_future_locked(tmp_path):
    folder = tmp_path / "videos"
    index = folder / "index.json"
    a = {
        "fight_id": "1",
        "path": "a.mp4",
        "date": "2025-01-01",
        "athlete_ids": ["a", "b"],
        "source": "local",
        "license": "private",
        "start_offset": 0,
    }
    for name in ["a.mp4", "b.mp4"]:
        (folder / name).write_bytes(b"same footage")
    index.write_text(json.dumps([a]))
    assert load_index(index)[0]["fight_id"] == "1"
    for updates, reason in (
        ({"fight_id": "2", "date": "2027-01-01"}, "sealed"),
        ({"date": "2026-01-01", "path": "b.mp4"}, "Duplicate fight"),
        ({"date": "2026-01-01", "path": "b.mp4", "fight_id": "2"}, "Duplicate video"),
    ):
        index.write_text(json.dumps([a, {**a, **updates}]))
        with pytest.raises(ValueError, match=reason):
            load_index(index)


def test_legacy_mobilenet_model_is_never_loaded(tmp_path):
    (tmp_path / "vision_model.json").write_text(
        json.dumps({"centers": {"possible": {"yes": [1.0], "no": [0.0]}}})
    )
    (tmp_path / "mobilenet.onnx").write_bytes(b"not a model")
    signal = feedback.Signal()
    assert signal(np.zeros((8, 8, 3), np.uint8), 0.0) == {"status": "experimental · untrained"}
    assert not hasattr(feedback, "mobilenet_features")
