import os
import stat

import pytest

from scripts import ufc_feedback as feedback
from ufc_analyzer.vision import dataset


def test_json_write_syncs_before_and_after_replace(tmp_path, monkeypatch):
    path = tmp_path / "snapshot.json"
    path.write_text("[]")
    expected = '[\n  "new"\n]'
    synced = []
    fsync = os.fsync

    def record_sync(fd):
        directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        if directory:
            assert path.read_text() == expected
            assert os.fstat(fd).st_ino == tmp_path.stat().st_ino
        else:
            assert path.read_text() == "[]"
            (temporary,) = set(tmp_path.iterdir()) - {path}
            assert temporary.read_text() == expected
        synced.append(directory)
        fsync(fd)

    monkeypatch.setattr(dataset.os, "fsync", record_sync)
    dataset._write(path, ["new"])
    assert synced == [False, True]
    assert list(tmp_path.iterdir()) == [path]


def test_json_write_cleans_up_partial_serialization(tmp_path):
    path = tmp_path / "snapshot.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        dataset._write(path, [1, float("nan")])
    assert path.read_text() == "[]"
    assert list(tmp_path.iterdir()) == [path]


def test_json_write_cleans_up_failed_replace(tmp_path, monkeypatch):
    path = tmp_path / "snapshot.json"
    path.write_text("[]")

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr(dataset.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        dataset._write(path, ["new"])
    assert path.read_text() == "[]"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("content", [b'[{"fight":', b"\xff", b'{"fight": "f"}', b"[null]"])
@pytest.mark.parametrize("read_first", [False, True])
def test_legacy_feedback_preserves_corruption(tmp_path, monkeypatch, content, read_first):
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    path = tmp_path / "feedback.json"
    path.write_bytes(content)

    if read_first:
        assert feedback.marks("f", "clip.mp4") == []
    mark = feedback.mark("f", "clip.mp4", 1, "p")

    (backup,) = tmp_path.glob("feedback.json.corrupt-*")
    assert backup.read_bytes() == content
    assert feedback.marks("f", "clip.mp4") == [mark]
