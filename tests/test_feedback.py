"""Synthetic visual inputs exercise the pipeline only, never prediction quality."""

import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from scripts import ufc_feedback as feedback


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
    with pytest.raises(ValueError):
        mark("f", "a.mp4", float("nan"), "p")
    with pytest.raises(ValueError):
        mark("f", "../a.mp4", 1, "p")


def test_real_espn_offsets_require_unedited_rounds(tmp_path):
    item = {"fight": "600053312/competitions/401762880", "year": 2025, "rounds": [[0, 300], [361, 661]]}
    plays = [
        {
            "period": {"number": 2},
            "type": {"id": "5", "text": "Round Start"},
            "wallclock": "2025-04-26T22:56:52Z",
        },
        {
            "period": {"number": 2},
            "type": {"id": "16", "text": "Submission Attempt"},
            "wallclock": "2025-04-26T22:58:26Z",
        },
    ]
    with closing(sqlite3.connect(tmp_path / "archive.sqlite")) as c:
        c.execute("create table fights(id,day,plays)")
        c.execute("insert into fights values(?,?,?)", (item["fight"], "2025-04-26", json.dumps(plays)))
        c.commit()
    assert feedback.weak_attempts(item) == []
    assert feedback.weak_attempts({**item, "continuous": True}) == [455]
    with pytest.raises(ValueError, match="year"):
        feedback.weak_attempts({**item, "year": 2024})


def test_duplicate_fight_content_and_future_locked(tmp_path):
    folder = tmp_path / "videos"
    a = {"fight": "1", "video": "a.mp4", "year": 2025, "rounds": [[0, 10]]}
    for name in ["a.mp4", "b.mp4"]:
        (folder / name).write_bytes(b"same footage")
    for updates in (
        {"year": 2027},
        {"year": 2026, "video": "b.mp4"},
        {"year": 2026, "video": "b.mp4", "fight": "2"},
    ):
        (folder / "index.json").write_text(json.dumps([a, {**a, **updates}]))
        with pytest.raises(ValueError):
            feedback.manifest()


def test_one_to_one_warnings():
    assert feedback.metrics([([0, 2, 30], [5, 41]), ([], [])]) == {
        "rounds": 2,
        "events": 2,
        "alerts": 3,
        "precision": 1 / 3,
        "recall": 0.5,
        "false_alarms_per_round": 1,
        "median_warning_seconds": 5,
    }


def test_train_and_holdout(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    items = []
    for i in [0, 1]:
        name = f"v{i}.avi"
        video = tmp_path / "videos" / name
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 2.5, (64, 64))
        assert writer.isOpened()
        try:
            for j in range(30):
                writer.write(np.full((64, 64, 3), 8 * j + i, np.uint8))
        finally:
            writer.release()
        items.append({"video": name, "fight": name, "year": 2025 + i, "reviewed": True, "rounds": [[0, 12]]})
        feedback.mark(name, name, 0.5, "f")
        feedback.mark(name, name, 1.9, "p")
        feedback.mark(name, name, 2.0, "a")
        feedback.mark(name, name, 3.2, "1")
        feedback.mark(name, name, 3.3, "b")
    feedback.mark("v1.avi", "v1.avi", 7.1, "p")
    (tmp_path / "videos/index.json").write_text(json.dumps(items))
    signal = feedback.Signal()
    signal.net = object()
    monkeypatch.setattr(
        feedback, "mobilenet_features", lambda net, frame: np.array([1.0, frame.mean() / 100])
    )
    report = feedback.train(signal, feedback.manifest())
    assert report["train_fights"] == ["v0.avi"]
    assert report["support"]["possible"] == {"yes": 1, "no": 1}
    assert report["support"]["threat_side"] == {"A": 1, "B": 1}
    assert report["held_out"]["fights"] == ["v1.avi"]
    assert report["held_out"]["possible"]["events"] == 2
    assert report["held_out"]["attempt_baseline"]["events"] == 1
    assert feedback.scan(signal, items)["queued"] >= 1
    assert not feedback.queue("v1.avi", "v1.avi")
