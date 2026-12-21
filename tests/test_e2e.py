"""The end-to-end runner on a tiny synthetic clip (fixture only, not evidence of accuracy)."""

import socket

import numpy as np
import pytest

from scripts import ufc_e2e
from ufc_analyzer.vision.stages import Tracker
from ufc_analyzer.vision.types import FightState


@pytest.fixture
def clip(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "clip.avi"
    patches = np.random.default_rng(7).integers(0, 256, (2, 40, 32, 3), dtype=np.uint8)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 96))
    assert writer.isOpened()
    try:
        for i in range(140):
            image = np.zeros((96, 160, 3), np.uint8)
            image[24:64, 12:44] = patches[0]
            image[24:64, 110:142] = patches[1]
            writer.write(image)
    finally:
        writer.release()
    return path, {"live": [[0, 14]], "boxes": [[12, 24, 32, 40], [110, 24, 32, 40]]}


def test_whole_clip_three_passes(clip):
    path, item = clip
    # The stub tracker needs boxes in the resized frame, so scale them like the runner scales the image.
    item["boxes"] = [[b[0] * 4, b[1] * 3.75, b[2] * 4, b[3] * 3.75] for b in item["boxes"]]
    report = ufc_e2e.run_fight(item, path, lambda i: Tracker(i["boxes"]), odds=(0.5, 0.5))
    assert report["exceptions"] == 0
    assert report["identical_model_output"]
    base, off, no_odds = (report["passes"][k] for k in ("baseline", "network_off", "odds_removed"))
    assert base["counts"]["frames"] == 7 and base["counts"]["non_live"] == 0
    assert off["network_blocked"] and off["connection_attempts_by_pipeline"] == 0
    assert set(base["stage_seconds"]) == set(ufc_e2e.STAGES)
    assert all(v["p95"] >= v["median"] >= 0 for v in base["stage_seconds"].values())
    assert base["decisions"] == {"hold": 7}  # untrained state: never a paper buy
    assert no_odds["decisions"] == {"none": 7}


def test_decision_only_uses_odds_after_the_model():
    sure = FightState(0.0, (0.9, 0.1), None, True, ())
    assert ufc_e2e.decide(sure, None)["action"] == "none"
    assert ufc_e2e.decide(sure, (0.5, 0.5))["action"] == "paper buy"
    assert ufc_e2e.decide(FightState(0.0, (0.9, 0.1), None, False, ()), (0.5, 0.5))["action"] == "hold"


def test_network_off_restores_sockets():
    connect = socket.socket.connect
    with ufc_e2e.network_off() as attempts, pytest.raises(OSError, match="^network disabled$"):
        socket.create_connection(("192.0.2.1", 9), timeout=1)
    assert attempts and socket.socket.connect is connect


def test_headline_names_the_key_numbers():
    base = {
        "counts": {"frames": 9},
        "end_to_end_seconds": {"service_median": 0.1, "service_p95": 0.2},
        "effective_fps": 8.0,
        "video_seconds_per_wall_second": 8.5,
        "peak_rss_mb": 300.0,
    }
    off = {"network_blocked": True, "connection_attempts_by_pipeline": 0}
    text = ufc_e2e.headline(
        {"exceptions": 0, "identical_model_output": True, "passes": {"baseline": base, "network_off": off}}
    )
    assert "Frames 9" in text and "0.100 s median" in text and "Network blocked: True, 0" in text


def test_custom_boxes_start_the_schedule_once():
    item = {"live": [[0, 14], [20, 30]], "boxes_at": 10}
    assert ufc_e2e.schedule(item) == [10, 11, 23, 26, 27]
