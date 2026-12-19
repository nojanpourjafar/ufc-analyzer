import json
import os
from unittest.mock import Mock, call

from scripts import http_guard, ufc_label_status, ufc_ringside
from ufc_analyzer.vision import dataset, pipeline


def test_pace_skips_invalid_timestamps(tmp_path):
    path = tmp_path / "contact.jsonl"
    rows = [
        {"id": str(i), "key": str(i), "position": "apart", "source": "person", "received": stamp}
        for i, stamp in enumerate([10, None, float("nan"), float("inf"), float("-inf"), "20"])
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    assert ufc_label_status.pace(path) == {"saves": 2, "sessions": 1, "median_seconds": 10}


def test_pose_hash_refreshes_after_same_size_and_mtime_replacement(tmp_path, monkeypatch):
    source = tmp_path / "v.mp4"
    source.write_bytes(b"old")
    index = tmp_path / "index.json"
    index.write_text(json.dumps([{"path": source.name, "live": [[0, 10]], "boxes": []}]))
    monkeypatch.setattr(dataset, "INDEX", index)
    cache = Mock(return_value=(tmp_path / "missing.npz", None, None))
    monkeypatch.setattr(pipeline, "_cache", cache)

    ufc_ringside.pose_for(source.name)
    original_hash = cache.call_args.args[0]

    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"new")
    stat = source.stat()
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(source)

    ufc_ringside.pose_for(source.name)
    assert cache.call_args.args[0] != original_hash


def test_refuse_restores_timeout_and_sends_403_after_drain_timeout(monkeypatch):
    handler = Mock()
    handler.headers = {"Content-Length": "10"}
    handler.connection.gettimeout.return_value = 30
    handler.rfile.read.side_effect = TimeoutError
    handler.rfile.read1.side_effect = [b"abc", TimeoutError]
    monkeypatch.setattr(http_guard, "time", Mock(monotonic=Mock(side_effect=[0, 0, 1.5])))

    http_guard.refuse(handler)

    assert handler.rfile.read1.call_args_list == [call(10), call(7)]
    assert handler.connection.settimeout.call_args_list == [call(2), call(0.5), call(30)]
    handler.send_error.assert_called_once_with(403)
