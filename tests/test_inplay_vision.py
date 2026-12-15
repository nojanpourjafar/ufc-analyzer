"""Pure inference checks and optional OpenCV integration using generated video."""

import json

import numpy as np
import pytest

from scripts.ufc_vision import LABELS, analyze, associate, detect_pose, smooth


def test_competing_identities_rejected():
    box = np.array([20.0, 20.0, 50.0, 50.0])
    other = box + [100, 0, 0, 0]
    assert associate([box, other], [(other, None), (box, None)]) == [1, 0]
    assert associate([box, box], [(box, None)]) == [None, None]
    assert associate([box, None], [(box, None), (box, None)]) == [None, None]


def test_smoothing_abstains_after_transition():
    a, b = np.eye(len(LABELS))[:2]
    old, label = smooth(a, None, 0.5, 0.75)
    assert label == "standing exchange"
    state, label = smooth(b, old, 0.5, 0.75)
    assert label == "unknown"
    assert smooth(b, state, 0.5, 0.75)[1] == "clinch"
    for invalid in [a[:-1], a * 2, a * np.nan, a * 2 - b]:
        with pytest.raises(ValueError, match="probability"):
            smooth(invalid, None, 0.5, 0.75)


def test_pose_coordinate_mapping():
    pytest.importorskip("cv2", reason="install the vision extra for DNN preprocessing")

    class OutputFixture:
        def setInput(self, blob):
            assert blob.shape == (1, 3, 640, 640)

        def forward(self):
            # 320x180 doubles in size with 140px of top padding.
            raw = np.zeros((1, 56, 2), np.float32)
            raw[0, :8, 0] = [80, 280, 80, 120, 0.8, 80, 250, 0.75]
            raw[0, :, 1] = raw[0, :, 0]
            return raw

    result = detect_pose(OutputFixture(), np.zeros((180, 320, 3), np.uint8))
    assert len(result) == 1
    box, landmarks = result[0]
    assert box.tolist() == [20, 40, 40, 60]
    assert landmarks[0] == [40, 55, 0.75]
    assert landmarks[1] is None


def test_two_tracks_then_camera_cut(tmp_path):
    cv2 = pytest.importorskip("cv2", reason="install the vision extra for video decoding")
    video = tmp_path / "motion.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 15, (320, 180))
    assert writer.isOpened()
    patches = np.random.default_rng(12).integers(0, 256, (2, 60, 40, 3), dtype=np.uint8)
    try:
        for i in range(32):
            frame = np.zeros((180, 320, 3), np.uint8)
            if i < 30:
                frame[40:100, 20 + i : 60 + i] = patches[0]
                frame[40:100, 240 - i : 280 - i] = patches[1]
            writer.write(frame)
    finally:
        writer.release()
    out = tmp_path / "overlay.json"
    initial = [[20, 40, 40, 60], [240, 40, 40, 60]]
    analyze(video, initial, out)
    data = json.loads(out.read_text())
    frames = data["frames"]
    assert len(frames) == 32
    assert data["width"] == 320 and data["height"] == 180 and data["fps"] == 15
    assert frames[29]["t"] == pytest.approx(29 / 15)
    assert frames[29]["boxes"][0][0] == pytest.approx(49, abs=2)
    assert frames[29]["boxes"][1][0] == pytest.approx(211, abs=2)
    assert min(frames[29]["tracking_confidence"]) >= 0.5
    assert frames[-1]["boxes"] == [None, None]
    assert frames[-1]["activity"] == [None, None]
    assert all(f["label"] == "unknown" and f["label_score"] is None for f in frames)
    with pytest.raises(ValueError, match="distinct"):
        analyze(video, [initial[0]] * 2, out)
    assert json.loads(out.read_text()) == data
    with pytest.raises(ValueError, match="max-frames"):
        analyze("camera:0", initial, out)
