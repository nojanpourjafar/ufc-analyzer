import json

import numpy as np

from scripts import ufc_windows as w
from ufc_analyzer.vision import pipeline
from ufc_analyzer.vision.types import Body, ContactRegion, Tracks

LIVE = [[10, 310], [320, 340]]


def lost():
    return (Body("lost", None, None, 0.0),) * 2


def test_clock_counts_only_live_time():
    at = w.clock_of(LIVE)
    assert at(9) is None and at(315) is None and at(340) is None
    assert at(10) == (1, 0) and at(309) == (1, 299)
    assert at(320) == (2, 0) and at(330) == (2, 10)


def test_fight_rows_align_labels_and_contact():
    item = {"fight_id": "f", "sha256": "x", "live": LIVE}
    region = ContactRegion((0, 0, 100, 50), 10.0, 2, None)
    tracks = [Tracks(11.0 + 0.5 * i, lost(), False, region) for i in range(6)]
    label = {
        "fight": "f",
        "t0": 10.0,
        "t1": 13.0,
        "origin": "audit",
        "key": "f:10",
        "position": "clinch",
        "control": "A",
    }
    rows = w.fight_rows(item, tracks, [label])
    assert len(rows) == 100 + 6
    first, second = rows[0], rows[1]
    assert (first["round"], first["clock"], first["position"]) == (1, 3, "clinch")
    assert first["has_data"] and first["contact"] == 1.0
    assert "position" not in second and not rows[5]["has_data"]
    assert rows[-1]["round"] == 2


def test_load_tracks_reads_current_cache_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pose = tmp_path / "m.onnx"
    pose.write_bytes(b"m")
    item = {"fight_id": "f", "sha256": "h", "live": LIVE, "boxes": [[0, 0, 1, 1]] * 2}
    assert w.load_tracks(item, pose) is None  # nothing cached
    path, key, _ = pipeline._cache("h", pose, None, item["boxes"], live=LIVE, boxes_at=13)
    row = np.zeros((), pipeline.POSE_ROW)
    row["t"], row["contact"] = 12.0, (1, 2, 30, 40)
    pipeline._save_cache(path, key, [row])
    (tracks,) = w.load_tracks(item, pose)
    assert tracks.t == 12.0 and tracks.contact.box == (1, 2, 30, 40)
    stale = dict(item, boxes=[[0, 0, 2, 2]] * 2)
    assert w.load_tracks(stale, pose) is None  # different key, so a different file
    path.write_bytes(b"junk")
    assert w.load_tracks(item, pose) is None  # unreadable counts as stale, never crashes


def test_main_lists_missing_caches(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "v.mp4"
    video.write_bytes(b"v")
    index = tmp_path / "index.json"
    index.write_text(
        json.dumps(
            [
                {
                    "path": "v.mp4",
                    "fight_id": "f",
                    "date": "2025-01-01",
                    "athlete_ids": ["a", "b"],
                    "source": "t",
                    "license": "t",
                    "start_offset": 0,
                    "live": LIVE,
                    "boxes": [[0, 0, 1, 1]] * 2,
                }
            ]
        )
    )
    (tmp_path / "m.onnx").write_bytes(b"m")
    code = w.main(["--index", str(index), "--pose", str(tmp_path / "m.onnx"), "--out", str(tmp_path / "o")])
    assert code == 1 and "ufc_fightvision cache f" in capsys.readouterr().out
