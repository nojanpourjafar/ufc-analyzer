"""Check the round cache against the actual export and G3 input grid."""

import shutil
from types import SimpleNamespace

import pytest

from scripts import ufc_e2e, ufc_windows
from ufc_analyzer.vision import danger, pipeline


def test_round_openers_reach_g3(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from tests.test_mut_track import StubCapture, StubTracker

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("tests.test_mut_track.SEEKS", [])
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: StubCapture())
    monkeypatch.setattr(pipeline, "PoseTracker", StubTracker)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=15 * 2**30))
    pose = tmp_path / "model"
    pose.write_bytes(b"model")
    item = {"fight_id": "0", "sha256": "abc", "boxes": [[1, 2, 3, 4]] * 2, "live": [[0, 300], [320, 335]]}
    pipeline.cache_rounds(item, "clip", pose)
    tracks = ufc_windows.load_tracks(item, pose)
    windows = ufc_windows.fight_rows(item, tracks)
    assert windows[100]["round"] == 2 and windows[100]["clock"] == 3 and windows[100]["has_data"]
    assert [t.t for t in tracks] == ufc_e2e.schedule(item)

    athletes = {f: [f, f + "b"] for f in ("0", "1", "2", "3")}
    rows, events = [], []
    for fight in athletes:
        for w in windows:
            rows.append(
                w
                | {
                    "fight": fight,
                    "active": danger.active(w["round"], w["clock"]),
                    "t": w["t1"],
                    "origin": "proposal",
                    "position": "ground" if w["round"] == 1 else "clinch",
                    "control": "A",
                }
            )
        for t in range(35, 316, 40):
            events.append({"fight": fight, "axis": "active", "kind": "attempt", "t": t})
    assert danger.g3(rows, events, athletes, draws=5)["model"]["attempts"] == 32
    rows[100]["has_data"] = False
    assert danger.g3(rows, events, athletes, draws=5)["verdict"] == "insufficient"
