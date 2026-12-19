from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
from queue import Queue
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ufc_analyzer.vision import broadcast as bc


def test_read_file_bug_without_opencv(monkeypatch):
    monkeypatch.setattr(bc, "cv2", None)
    assert bc.read_file_bug("video.mp4", 0) is None


def test_read_file_bug_waits_for_capture_lock(monkeypatch):
    lock = getattr(bc, "_DECODE_LOCK", Lock())
    attempts = Queue()

    @contextmanager
    def observe_lock():
        attempts.put("lock")
        with lock:
            yield

    def check_locked(*args):
        assert lock.locked()

    def capture(*args):
        attempts.put("capture")
        return SimpleNamespace(set=check_locked, read=read, release=check_locked)

    def read():
        check_locked()
        return False, None

    monkeypatch.setattr(bc, "_DECODE_LOCK", observe_lock(), raising=False)
    monkeypatch.setattr(bc, "cv2", SimpleNamespace(VideoCapture=capture, CAP_PROP_POS_MSEC=0))
    with ThreadPoolExecutor(max_workers=1) as executor:
        with lock:
            result = executor.submit(bc.read_file_bug, "video.mp4", 0)
            assert attempts.get(timeout=5) == "lock"
            assert attempts.empty()
        assert result.result(timeout=5) is None
        assert attempts.get_nowait() == "capture"


def test_audio_present_caches_metadata_per_path(monkeypatch, tmp_path):
    handler = b"hdlr" + bytes(8) + b"soun"
    moov = (8 + len(handler)).to_bytes(4, "big") + b"moov" + handler
    open_metadata = Mock(side_effect=[BytesIO(moov), BytesIO(b"\0\0\0\x08moov")])
    monkeypatch.setattr(bc, "open", open_metadata, raising=False)
    with_audio = tmp_path / "sound.mp4"
    silent = tmp_path / "silent.mp4"

    assert bc.audio_present(with_audio) is True
    assert bc.audio_present(str(with_audio)) is True
    assert bc.audio_present(silent) is False
    assert bc.audio_present(silent) is False
    assert open_metadata.call_count == 2


@pytest.mark.parametrize(
    ("digits", "expected"), [("459", 299.0), ("460", None), ("500", 300.0), ("501", None), ("900", None)]
)
def test_read_clock_limits_seconds_to_round_length(monkeypatch, digits, expected):
    templates = {f"c{digit}_0": np.array([digit]) for digit in range(10)}
    glyphs = [(i, np.array([int(digit)])) for i, digit in enumerate(digits)]
    monkeypatch.setattr(bc, "clock_glyphs", lambda *_: glyphs)

    assert bc.read_clock(None, None, templates) == expected
