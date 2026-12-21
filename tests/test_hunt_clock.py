"""Clock direction: the score bug reads seconds LEFT; Frame.clock is seconds ELAPSED."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="score bug tests need OpenCV")

from tests.test_broadcast import _frame, _glyph_templates
from ufc_analyzer.inplay_risk import ROUND
from ufc_analyzer.vision import broadcast as bc


def test_pip_round_near_left_edge_clamps_slice_start():
    gray = np.zeros((100, 200), np.uint8)
    gray[38:42, 0:30] = 255  # first pip lit; a negative start would wrap and read nothing
    assert bc.pip_round(gray, ("ufcp", 5, 0, 1.0)) == 1


def test_bug_clock_is_left_and_the_route_reports_it_as_left(monkeypatch, tmp_path):
    templates = _glyph_templates()
    bug = bc.read_bug(_frame(templates, clock="4:05"), templates=templates)
    assert bug.clock_left == 245.0  # 4:05 showing in a 5:00 round
    assert ROUND - bug.clock_left == 55.0  # elapsed, the unit Frame.clock and the stages expect

    from scripts import ufc_ringside
    from ufc_analyzer.vision import dataset

    index = tmp_path / "index.json"
    index.write_text(json.dumps([{"path": "v.mp4", "names": []}]))
    monkeypatch.setattr(dataset, "INDEX", index)
    monkeypatch.setattr(bc, "read_file_bug", lambda *a: bug)
    monkeypatch.setattr(bc, "audio_present", lambda p: True)
    # the route (and the page that shows it as a countdown) stays in seconds left
    assert ufc_ringside.bug_for("v.mp4", 1.0)["clock"] == 245.0


def test_bug_elapsed_converts_seconds_left():
    assert bc.Bug(True, 1, 245.0).elapsed() == 55.0
    assert bc.Bug(True, 1, 0.0).elapsed() == 300
    assert bc.Bug(True, 1, None).elapsed() is None
