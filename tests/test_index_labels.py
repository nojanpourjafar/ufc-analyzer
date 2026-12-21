import json
from functools import partial
from io import BytesIO
from types import SimpleNamespace

import pytest

from scripts import ufc_feedback as feedback
from scripts import ufc_ringside as ringside
from ufc_analyzer.vision import dataset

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
        with pytest.raises(ValueError, match="Invalid hash, source or fighter"):
            mark(1, "p", **invalid)
    assert [mark(1, k)["label"] for k in "mMeE"] == ["position", "moment", "position", "finish"]


def test_blind_repeats(mark):
    queue = partial(feedback.queue, "f", "v.mp4", sha256=HASH, repeat=True)
    for i in range(20):
        mark(i, "2")
    one, two = queue()["moments"]
    assert set(one) == {"id", "t"} and one["t"] < 10 <= two["t"]
    mark(one["t"], "2", repeat=one["id"])
    with pytest.raises(ValueError, match="Invalid or already answered repeat"):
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


@pytest.fixture
def routes(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    index = tmp_path / "index.json"
    video = index.parent / "v.mp4"
    video.write_bytes(b"0123456789")
    index.write_text(
        json.dumps(
            [
                {
                    "fight_id": "f",
                    "path": video.name,
                    "date": "2024-01-01",
                    "athlete_ids": ["a", "b"],
                    "names": ["Red", "Blue"],
                    "start_offset": 1,
                    "source": "synthetic",
                    "license": "synthetic",
                }
            ]
        )
    )
    monkeypatch.setattr(dataset, "INDEX", index)
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    monkeypatch.setattr(
        cv2,
        "VideoCapture",
        lambda _: SimpleNamespace(
            get=lambda prop: 30 if prop == cv2.CAP_PROP_FPS else 3000, release=lambda: None
        ),
    )
    host = "127.0.0.1:8765"
    server = SimpleNamespace(host=host, fight=ringside.indexed_fight("f", False))

    def request(path, data=None, **overrides):
        body = json.dumps(data).encode() if data is not None else b""
        headers = {"Host": host, "Origin": f"http://{host}", "Content-Length": len(body), **overrides}
        method = "POST" if data is not None else "GET"
        raw = f"{method} {path} HTTP/1.0\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items())
        response = BytesIO()
        connection = SimpleNamespace(
            makefile=lambda *_: BytesIO(raw.encode() + b"\r\n" + body),
            sendall=response.write,
            settimeout=lambda _: None,
            gettimeout=lambda: None,
        )
        ringside.Handler(connection, ("127.0.0.1", 2020), server)
        head, content = response.getvalue().split(b"\r\n\r\n", 1)
        if b"Content-Type: application/json" in head:
            content = json.loads(content)
        return int(head.split(maxsplit=2)[1]), head, content

    return request, server


def test_label_media_routes(routes):
    request, server = routes
    assert b"Fight labels" in request("/")[2]
    state = request("/state")[2]
    assert state["names"] == ["Red", "Blue"] and state["fps"] == 30 and state["duration"] == 100
    assert state["start"] == 1 and state["sha256"] == dataset.file_hash(server.fight.path)
    assert set(state["keys"]) == set(feedback.INDEX_KEYS)
    assert request("/video")[2] == b"0123456789"
    for range_, body, expected in [
        ("bytes=2-4", b"234", b"bytes 2-4/10"),
        ("bytes=6-", b"6789", b"bytes 6-9/10"),
        ("bytes=-2", b"89", b"bytes 8-9/10"),
    ]:
        code, headers, got = request("/video", Range=range_)
        assert (code, got) == (206, body) and b"Content-Range: " + expected in headers
    for range_ in ("bytes=10-", "bytes=3-2", "bytes=1-2,4-5", "bytes=-0", "bytes=" + "9" * 5000 + "-"):
        code, headers, _ = request("/video", Range=range_)
        assert code == 416 and b"Content-Range: bytes */10" in headers
    assert request("/index.json")[0] == 404
    assert request("/video", Host="example.invalid")[0] == 403


def test_label_write_and_repeat_routes(routes, tmp_path):
    request, server = routes
    data = {"video": "v.mp4", "fighter": "A", "t": 3, "key": "p"}
    assert request("/mark", data, Origin="http://example.invalid")[0] == 403
    assert request("/frame", data)[0] == 404
    for override in ({"video": "../v.mp4"}, {"video": "x.mp4"}, {"t": True}, {"t": 100}, {"repeat": False}):
        assert "error" in request("/mark", {**data, **override})[2]
    assert not (tmp_path / "index_feedback.jsonl").exists()

    mark = {**data, "request_id": "1" * 32}
    first = request("/mark", mark)[2]
    assert first == request("/mark", mark)[2]
    assert "error" in request("/mark", {**mark, "fighter": "B"})[2]
    assert (first["fight"], first["sha256"], first["source"], first["label"]) == (
        "f",
        server.fight.sha256,
        "person",
        "possible",
    )
    undo = {**data, "key": "u", "request_id": "2" * 32}
    assert request("/mark", undo)[2] == request("/mark", undo)[2]
    assert not feedback.active_marks("f", "v.mp4", server.fight.sha256)
    assert request("/mark", mark)[2] == first
    assert not feedback.active_marks("f", "v.mp4", server.fight.sha256)

    for t in range(10):
        assert request("/mark", {**data, "key": "1", "t": t})[2]["label"] == "attempt"
    (tmp_path / "review_queue.json").write_text(json.dumps([{"fight": "f", "video": "v.mp4", "t": 20}]))
    assert request("/queue", data)[2]["moments"] == [{"t": 20, "id": None}]
    server.fight = ringside.indexed_fight("f", True)
    [moment] = request("/queue", data)[2]["moments"]
    assert set(moment) == {"id", "t"}
    answer = {**data, "key": "1", "t": moment["t"], "repeat": moment["id"], "request_id": "3" * 32}
    assert "error" in request("/mark", {**answer, "t": moment["t"] + 1})[2]
    assert "error" in request("/mark", {**answer, "repeat": True})[2]
    assert "error" in request("/mark", {**answer, "key": "u"})[2]
    assert request("/mark", answer)[2] == request("/mark", answer)[2]
    assert request("/queue", data)[2] == {"moments": [], "agreed": 1, "checked": 1}
    undo = {**undo, "repeat": True, "request_id": "4" * 32}
    assert request("/mark", undo)[2] == request("/mark", undo)[2]
    assert request("/queue", data)[2] == {"moments": [moment], "agreed": 0, "checked": 0}


def test_torn_log_preserves_marks_undo_and_queue(mark, tmp_path, caplog):
    first = mark(1, "p")
    path = tmp_path / "index_feedback.jsonl"
    damaged = path.read_bytes() + b'{}\n{"fight":"f","video":"v.mp4","partial":"\xe2'
    path.write_bytes(damaged)
    (tmp_path / "review_queue.json").write_text(json.dumps([{"fight": "f", "video": "v.mp4", "t": 10}]))
    later = mark(10, "1", request_id="b" * 32)
    assert path.read_bytes().startswith(damaged + b"\n")
    assert mark(10, "1", request_id="b" * 32) == later
    assert feedback.active_marks("f", "v.mp4", HASH) == [first, later]
    assert "index_feedback.jsonl:3" in caplog.text
    assert not feedback.queue("f", "v.mp4", sha256=HASH)["moments"]
    assert mark(11, "u")["target"] == later["id"]
    assert feedback.queue("f", "v.mp4", sha256=HASH)["moments"] == [{"id": None, "t": 10}]
    last = mark(12, "s")
    assert feedback.active_marks("f", "v.mp4", HASH) == [first, last]


def test_orphan_undo_does_not_remove_other_marks(mark, tmp_path):
    first = mark(1, "p")
    path = tmp_path / "index_feedback.jsonl"
    with path.open("a") as log:
        print(json.dumps(dict(first, label="undo", target="missing", id="c" * 32)), file=log)
    assert feedback.active_marks("f", "v.mp4", HASH) == [first]


def test_mark_synced_under_lock(mark, tmp_path, monkeypatch):
    import fcntl
    import os
    from unittest.mock import Mock

    path = tmp_path / "index_feedback.jsonl"

    def synced(fd):
        assert json.loads(path.read_bytes())["label"] == "possible"
        with (
            path.open() as reader,
            pytest.raises(BlockingIOError, match="Resource temporarily unavailable$"),
        ):
            fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)

    sync = Mock(side_effect=synced)
    monkeypatch.setattr(os, "fsync", sync)
    mark(1, "p")
    sync.assert_called_once()


def test_label_session_backs_up_existing_log(routes, tmp_path):
    request, _ = routes
    request("/mark", {"video": "v.mp4", "fighter": "A", "t": 3, "key": "p"})
    before = (tmp_path / "index_feedback.jsonl").read_bytes()
    ringside.indexed_fight("f", True)
    request("/mark", {"video": "v.mp4", "fighter": "B", "t": 4, "key": "p"})
    [backup] = tmp_path.glob("index_feedback.*.bak")
    assert backup.read_bytes() == before


def test_queue_save_leaves_other_writers_temp_untouched(tmp_path):
    temp = tmp_path / "review_queue.tmp"
    temp.write_bytes(b"in progress")
    feedback.save(tmp_path / "review_queue.json", [{"t": 1}])
    assert temp.read_bytes() == b"in progress"
