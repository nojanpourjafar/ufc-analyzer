"""Exit checks use ordinary indexed caches and the loopback labeler, all in scratch storage."""

import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import ufc_feedback as feedback
from scripts import ufc_label_status, ufc_ringside, ufc_windows
from ufc_analyzer.vision import dataset, gates, pipeline
from ufc_analyzer.vision.pose import DEFAULT_MODEL


def rid(i):
    return f"{i:032x}"


def call(server, path, data=None, headers=None, raw=None):
    body = raw if raw is not None else json.dumps(data).encode()
    handler = ufc_ringside.Handler.__new__(ufc_ringside.Handler)
    handler.server, handler.path = server, path
    handler.headers = {
        "Host": server.host,
        "Origin": "http://" + server.host,
        "Content-Length": str(len(body)),
        **(headers or {}),
    }
    handler.rfile = BytesIO(body)
    handler.connection = Mock()
    handler.command = "GET" if data is raw is None else "POST"
    handler.send = Mock()
    handler.send_error = Mock()
    handler.video = lambda file: handler.send(file.read_bytes())
    getattr(handler, "do_" + handler.command)()
    if handler.send_error.called:
        return handler.send_error.call_args.args[0], None
    sent = handler.send.call_args
    result = sent.args[0]
    if isinstance(result, dict):
        result = json.loads(json.dumps(result, allow_nan=False))
    return sent.kwargs.get("status", 200), result


@pytest.fixture
def footage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(feedback, "ROOT", tmp_path / "data")
    dataset.INDEX.parent.mkdir(parents=True)
    video = dataset.INDEX.parent / "f.mp4"
    video.write_bytes(b"footage")
    DEFAULT_MODEL.parent.mkdir(parents=True)
    DEFAULT_MODEL.write_bytes(b"model")
    entry = {
        "path": video.name,
        "fight_id": "f",
        "date": "2025-01-01",
        "athlete_ids": ["Ann", "Bo"],
        "source": "test",
        "license": "test",
        "start_offset": 0,
        "boxes": [[40, 20, 60, 100], [300, 20, 60, 100]],
        "live": [[0, 15], [20, 40]],
    }
    dataset.INDEX.write_text(json.dumps([entry]))
    path, key, _ = ufc_ringside.pose_cache(entry, dataset.INDEX.parent)
    rows = np.zeros(10, pipeline.POSE_ROW)
    rows["t"] = [6, 7, 8, 9, 10, 11, 12, 23, 24, 25]
    rows["contact"][[0, 1, 4, 6, 8]] = (40, 20, 200, 100)
    rows["cut"][5] = True
    rows["boxes"][2] = entry["boxes"][::-1]
    rows["confidence"][2] = 0.9
    pipeline._save_cache(path, key, rows, size=[640, 360])
    return video, feedback.ROOT / "labels" / "exits.json"


def test_queue_save_resume_undo_and_guard(footage):
    from ufc_analyzer.vision.exits import read_exits

    video, path = footage
    server = SimpleNamespace(host="127.0.0.1:0", fight=ufc_ringside.contact_session(exits=True))
    assert "Exit checks" in call(server, "/")[1]
    assert call(server, "/video?f") == (200, video.read_bytes())
    assert call(server, "/video?other")[0] == 404
    state = call(server, "/next", {})[1]
    item = state["item"]
    assert (state["done"], state["total"], item["t"]) == (0, 2, 8)
    assert item["boxes"] == [[300, 20, 60, 100], [40, 20, 60, 100]]
    assert "outcome" not in item and "identity" not in item
    assert not path.exists()
    good = {"key": item["key"], "outcome": "ok", "request_id": rid(1)}
    for bad in ({"key": "any"}, {"outcome": "correct"}, {"outcome": True}, {"request_id": "x"}):
        assert call(server, "/save", good | bad)[0] == 400
    for header in ("Host", "Origin"):
        assert call(server, "/save", good, {header: "bad"})[0] == 403
    assert call(server, "/save", raw=b"")[0] == 400
    assert not path.exists()
    with ThreadPoolExecutor(2) as pool:
        assert [r[0] for r in pool.map(lambda _: call(server, "/save", good), range(2))] == [200, 200]
    assert call(server, "/save", good | {"outcome": "swap"})[0] == 400
    assert call(server, "/save", good | {"request_id": rid(2)})[0] == 400
    server.fight = ufc_ringside.contact_session(exits=True)
    next_item = call(server, "/next", {})[1]["item"]
    assert next_item["boxes"] == [None, None] and next_item["t"] == 25
    assert (
        call(server, "/save", {"key": next_item["key"], "outcome": "lost", "request_id": rid(3)})[1]["done"]
        == 2
    )
    answers = read_exits(path, ufc_windows.load_all(dataset.INDEX))
    assert answers == json.loads(path.read_text())
    assert gates.g1_identity(answers) == {"exits": 2, "swaps": 0, "lost": 1, "verdict": "unresolved"}
    for row in answers:
        assert (
            row["sha256"] == dataset.file_hash(video) and row["tracker_version"] == pipeline.TRACKER_VERSION
        )
    for _ in range(2):
        assert call(server, "/undo", {"target": rid(3)})[1]["item"] == next_item
    assert len(json.loads(path.read_text())) == 1


@pytest.mark.parametrize("change", ["video", "tracker"])
def test_stale_exits_are_not_reused_or_overwritten(footage, change, monkeypatch, capsys):
    from ufc_analyzer.vision.exits import read_exits

    video, path = footage
    server = SimpleNamespace(host="127.0.0.1:0", fight=ufc_ringside.contact_session(exits=True))
    item = call(server, "/next", {})[1]["item"]
    good = {"key": item["key"], "outcome": "swap", "request_id": rid(1)}
    second = call(server, "/save", good)[1]["item"]
    before = path.read_bytes()
    audit = path.with_name("audit.json")
    audit.write_text(json.dumps({"windows": [], "repeats": []}))
    labels = path.with_name("contact.jsonl")
    assert "Exit checks 1/100" in ufc_label_status.render(ufc_label_status.status(labels, audit))
    if change == "video":
        video.write_bytes(b"replacement")
    else:
        monkeypatch.setattr(pipeline, "TRACKER_VERSION", pipeline.TRACKER_VERSION + 1)
    assert call(server, "/save", good | {"key": second["key"], "request_id": rid(2)})[0] == 400
    assert read_exits(path, ufc_windows.load_all(dataset.INDEX)) == []
    assert ufc_label_status.status(labels, audit)["exits"] == 0
    labels.touch()
    with pytest.raises(SystemExit, match="stale"):
        ufc_label_status.main(["--labels", str(labels), "--audit", str(audit), "--json"])
    assert json.loads(capsys.readouterr().out)["exits"] == 0
    assert path.read_bytes() == before
    server.fight = ufc_ringside.contact_session(exits=True)
    assert call(server, "/next", {})[1]["total"] == 0


def test_fresh_answer_archives_stale_duplicate_and_rejected_rows(footage):
    from ufc_analyzer.vision.exits import read_exits

    _, path = footage
    server = SimpleNamespace(host="127.0.0.1:0", fight=ufc_ringside.contact_session(exits=True))
    first = call(server, "/next", {})[1]["item"]
    save = {"key": first["key"], "outcome": "ok", "request_id": rid(1)}
    call(server, "/save", save)
    [row] = json.loads(path.read_text())
    stale = [
        row,
        row | {"id": rid(2), "outcome": "lost"},
        row | {"outcome": "unknown"},
        row | {"sha256": "old"},
    ]
    path.write_text(json.dumps(stale))
    tracks = ufc_windows.load_all(dataset.INDEX)
    assert read_exits(path, tracks) == []
    assert call(server, "/next", {})[1]["done"] == 0
    assert call(server, "/save", save | {"request_id": rid(3)})[0] == 200
    [backup] = path.parent.glob("exits-*.bak")
    assert json.loads(backup.read_text()) == stale
    assert json.loads(path.read_text()) == read_exits(path, tracks) == [row | {"id": rid(3)}]


def test_answers_survive_while_another_fight_lacks_its_cache(footage):
    video, path = footage
    server = SimpleNamespace(host="127.0.0.1:0", fight=ufc_ringside.contact_session(exits=True))
    first = call(server, "/next", {})[1]["item"]
    call(server, "/save", {"key": first["key"], "outcome": "swap", "request_id": rid(1)})
    (entry,) = json.loads(dataset.INDEX.read_text())
    (video.parent / "g.mp4").write_bytes(b"other")
    other = entry | {"path": "g.mp4", "fight_id": "g", "athlete_ids": ["Cy", "Di"], "date": "2025-02-01"}
    dataset.INDEX.write_text(json.dumps([entry, other]))
    cache = ufc_ringside.pose_cache(entry, video.parent)[0]
    target, key, _ = ufc_ringside.pose_cache(other, video.parent)
    with np.load(cache) as saved:
        pipeline._save_cache(target, key, saved["rows"], size=[640, 360])
    away = cache.rename(cache.with_suffix(".away"))
    server.fight = ufc_ringside.contact_session(exits=True)
    item = call(server, "/next", {})[1]["item"]
    call(server, "/save", {"key": item["key"], "outcome": "ok", "request_id": rid(2)})
    assert [r["fight"] for r in json.loads(path.read_text())] == [entry["fight_id"], "g"]
    away.rename(cache)
    server.fight = ufc_ringside.contact_session(exits=True)
    assert call(server, "/next", {})[1]["done"] == 2


def test_contact_video_uses_the_whole_encoded_fight_id(tmp_path):
    video = tmp_path / "fight.mp4"
    video.write_bytes(b"correct")
    fights = {"card #2": {"path": video}}
    server = SimpleNamespace(
        host="127.0.0.1:0", fight=SimpleNamespace(contact=True, key="contact", fights=fights)
    )
    assert call(server, "/video?card%20%232") == (200, b"correct")
