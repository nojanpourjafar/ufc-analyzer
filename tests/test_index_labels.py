import json
from functools import partial

import pytest

from scripts import ufc_feedback as feedback

HASH = "a" * 64


@pytest.fixture
def mark(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    return partial(feedback.mark, "f", "v.mp4", sha256=HASH, fighter="A")


def test_event_history_and_sources(mark, tmp_path):
    mark(1, "p")
    mark(1, "1", fighter="B")
    mark(1, "p", source="model")
    mark(1, "1", source="play-by-play")
    undo = mark(2, "u")
    rows = [json.loads(line) for line in (tmp_path / "index_feedback.jsonl").read_text().splitlines()]
    assert [r["label"] for r in rows] == ["possible", "attempt", "possible", "attempt", "undo"]
    assert undo["target"] == rows[1]["id"]
    assert feedback.active_marks("f", "v.mp4", HASH) == [rows[0], rows[2], rows[3]]
    assert not feedback.active_marks("f", "v.mp4", "b" * 64)
    for invalid in ({"fighter": None}, {"source": "unknown"}, {"sha256": "short"}):
        with pytest.raises(ValueError):
            mark(1, "p", **invalid)
    assert [mark(1, k)["label"] for k in "mMeE"] == ["position", "moment", "position", "finish"]


def test_blind_repeats(mark):
    queue = partial(feedback.queue, "f", "v.mp4", sha256=HASH, repeat=True)
    for i in range(20):
        mark(i, "2")
    one, two = queue()["moments"]
    assert set(one) == {"id", "t"} and one["t"] < 10 <= two["t"]
    mark(one["t"], "2", repeat=one["id"])
    with pytest.raises(ValueError):
        mark(one["t"], "2", repeat=one["id"])
    mark(two["t"], "1", repeat=two["id"])
    assert queue() == {"moments": [], "agreed": 1, "checked": 2}
    mark(20, "u", repeat=True)
    assert queue() == {"moments": [two], "agreed": 1, "checked": 1}
    mark(two["t"], "2", repeat=two["id"], fighter="B")
    assert queue()["agreed"] == 1


def test_candidates_are_only_proposals(mark, tmp_path):
    (tmp_path / "review_queue.json").write_text(json.dumps([{"fight": "f", "video": "v.mp4", "t": 3}]))
    queue = partial(feedback.queue, "f", "v.mp4", sha256=HASH)
    mark(3, "1", source="model")
    assert queue()["moments"] == [{"t": 3, "id": None}]
    mark(3, "f")
    assert not queue()["moments"]
