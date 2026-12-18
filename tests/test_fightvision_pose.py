"""Offline RTMO output fixtures in 640x640 letterbox coordinates."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.ufc_fightvision import main
from ufc_analyzer.vision.pipeline import run
from ufc_analyzer.vision.pose import PoseTracker, detections, letterbox
from ufc_analyzer.vision.types import Frame

cv2 = pytest.importorskip("cv2")
BOXES = [[40, 20, 32, 120], [240, 20, 32, 120]]
BLUE, RED, REF = (230, 10, 10), (10, 10, 230), (10, 230, 10)


class Session:
    xs = (40, 240)

    def run(self, outputs, inputs):
        assert outputs == ["dets", "keypoints"]
        assert inputs["input"].shape == (1, 3, 640, 640)
        dets = [[2 * x, 200, 2 * x + 64, 440, 0.95] for x in self.xs]
        joints = [[[2 * x + 32, 210 + 12 * i, 0.9] for i in range(17)] for x in self.xs]
        return np.array([dets], np.float32), np.array([joints], np.float32)


@pytest.fixture
def session(monkeypatch):
    session = Session()
    monkeypatch.setitem(
        sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=lambda *a, **kw: session)
    )
    return session


def scene(people, background=0):
    image = np.full((160, 320, 3), background, np.uint8)
    for x, colour in people:
        image[20:140, x : x + 32] = colour
    return image


def test_letterbox(session):
    image = scene([(40, BLUE)])
    tensor, scale, pad = letterbox(image)
    assert tensor.dtype == np.float32 and scale == 2
    np.testing.assert_array_equal(pad, [0, 160])
    np.testing.assert_array_equal(tensor[0, :, 0, 0], [114] * 3)
    np.testing.assert_array_equal(tensor[0, :, 220, 90], BLUE)
    box, joints, _ = next(detections(session, image))
    np.testing.assert_array_equal(box, BOXES[0])
    np.testing.assert_array_equal(joints[0, :2], [56, 25])


@pytest.fixture
def step(session):
    tracker = PoseTracker(BOXES, "model")

    def update(t, people, background=0):
        session.xs = [x for x, _ in people]
        return tracker.update(Frame(t / 10, scene(people, background)))

    return tracker, update


def positions(tracks):
    return [b.box[0] if b.box else None for b in tracks.bodies]


def test_crossing_and_referee(step):
    tracker, update = step
    assert positions(update(0, [(40, BLUE), (240, RED)])) == [40, 240]
    assert positions(update(1, [(130, REF), (200, RED), (80, BLUE)])) == [80, 200]
    assert positions(update(2, [(120, BLUE), (160, RED)])) == [120, 160]
    assert positions(update(3, [(120, RED), (160, BLUE)])) == [160, 120]
    one = update(4, [(80, REF), (200, BLUE)])
    assert not one.cut and positions(one) == [200, None]
    both = update(5, [(40, REF)])
    assert not both.cut and positions(both) == [None, None]
    hidden = update(6, [])
    assert not hidden.cut and positions(hidden) == [None, None]
    cut = update(7, [(40, RED), (240, BLUE)], 180)
    assert cut.cut and positions(cut) == [240, 40]
    tracker.swap()
    assert positions(update(8, [(240, BLUE), (40, RED)], 180)) == [40, 240]


def test_ambiguous_cut_stays_lost(step):
    _, update = step
    people = [(40, BLUE), (240, BLUE)]
    assert positions(update(0, people)) == [40, 240]
    cut = update(1, people, 180)
    assert cut.cut and positions(cut) == [None, None]
    assert positions(update(2, people, 180)) == [None, None]


@pytest.fixture
def clip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("clip.avi")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 160))
    assert writer.isOpened()
    try:
        for _ in range(4):
            writer.write(scene([(40, BLUE), (240, RED)]))
    finally:
        writer.release()
    return path


def test_cache_and_overlay(clip, session, monkeypatch):
    model = Path("model.onnx")
    model.write_bytes(b"model")
    main(
        [
            "run",
            str(clip),
            "--pose",
            str(model),
            "--fps",
            "5",
            "--boxes",
            *map(str, BOXES[0] + BOXES[1]),
            "--overlay",
            "drawn.avi",
            "--out",
            "results.jsonl",
        ]
    )
    rows = [json.loads(line) for line in Path("results.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["tracks"]["bodies"][0]["joints"][0][:2] == [56, 25]
    cap = cv2.VideoCapture("drawn.avi")
    try:
        ok, image = cap.read()
        assert ok and cap.get(cv2.CAP_PROP_FRAME_COUNT) == 2 and cap.get(cv2.CAP_PROP_FPS) == 5
        assert image[80, 56, 1] > 90 and image[80, 256, 1] > 90
    finally:
        cap.release()
    (cache,) = Path("data/pose").glob("*.npz")
    with monkeypatch.context() as m:
        m.setattr(cv2, "VideoCapture", lambda *args: pytest.fail("decoded twice"))
        replay = list(run(clip, BOXES, pose=model, fps=5))
        assert json.loads(json.dumps([r["tracks"] for r in replay])) == [r["tracks"] for r in rows]
        assert replay[-1]["dropped"] == 2
    with np.load(cache) as data:
        saved = data["rows"]
    np.savez_compressed(cache, key="stale", rows=saved)
    with pytest.raises(ValueError, match="Stale"):
        list(run(clip, BOXES, pose=model, fps=5))
    assert len(list(run(clip, BOXES, pose=model, fps=10))) == 4
    model.write_bytes(b"changed")
    assert len(list(run(clip, BOXES, pose=model, fps=5))) == 2
    with clip.open("ab") as stream:
        stream.write(b"trailing bytes")
    assert len(list(run(clip, BOXES, pose=model, fps=5))) == 2
    assert len(list(Path("data/pose").glob("*.npz"))) == 4


def test_add_check(clip, capsys):
    args = [
        "--fight",
        "id",
        "--date",
        "2025-01-02",
        "--athletes",
        "a",
        "b",
        "--source",
        "local",
        "--license",
        "owned",
    ]
    main(["add", str(clip), *args, "--offset", "0.1"])
    index = Path("data/videos/index.json")
    (entry,) = json.loads(index.read_text())
    assert entry["start_offset"] == 0.1 and (index.parent / entry["path"]).samefile(clip)
    with pytest.raises(SystemExit):
        main(["add", str(clip), *args])
    main(["freeze", str(index)])
    other = Path("other.avi")
    other.write_bytes(b"different")
    args[1] = "second"
    with pytest.raises(SystemExit):
        main(["add", str(other), *args])
    assert "frozen" in capsys.readouterr().err
    assert json.loads(index.read_text()) == [entry]
    index.write_text(json.dumps([entry, {"fight_id": "missing"}]))
    main(["check"])
    output = capsys.readouterr().out
    assert "id duration=0.40s fps=10 resolution=320x160 readable=yes missing=none" in output
    assert "Free disk space" in output and "readable=no missing=path,date,source,license" in output


def test_cut_near_tie_across_colour_threshold(step):
    _, update = step
    update(0, [(40, (20, 10, 10)), (240, (184, 10, 10))])
    cut = update(1, [(40, (100, 10, 10)), (240, (104, 10, 10))], 180)
    assert cut.cut and positions(cut) == [None, None]


def test_motion_separates_same_colour_until_cut(step):
    _, update = step
    for t, (a, b) in enumerate([(40, 240), (80, 200), (120, 160), (160, 120)]):
        assert positions(update(t, [(min(a, b), BLUE), (max(a, b), BLUE)])) == [a, b]


def test_cut_keeps_one_clear_identity_before_both_return(step):
    _, update = step
    update(0, [(40, BLUE), (240, RED)])
    cut = update(1, [(40, REF), (240, BLUE)], 180)
    assert cut.cut and positions(cut) == [240, None]
    recovered = update(2, [(40, RED), (140, REF), (240, BLUE)], 180)
    assert not recovered.cut and positions(recovered) == [240, 40]


def test_round_cache_filters_breaks_and_stops_on_low_disk(clip, session, monkeypatch):
    import shutil

    from ufc_analyzer.vision.pipeline import cache_rounds

    item = {"sha256": "abc", "boxes": BOXES, "live": [[0, 14], [20, 29]]}

    class Capture:
        def get(self, prop):
            return 30

        def set(self, prop, ms):
            return True

        def read(self):
            return True, scene([(40, BLUE), (240, RED)])

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture())
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=11 * 2**30))
    with pytest.raises(OSError, match="12 GiB"):
        cache_rounds(item, clip, "model")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=15 * 2**30))
    with np.load(cache_rounds(item, clip, "model")) as cache:
        assert cache["rows"]["t"].tolist() == [3, 6, 11, 26]


def test_sparse_recovery_without_scene_change(step):
    _, update = step
    update(0, [(40, BLUE), (240, RED)])
    later = update(50, [(40, RED), (240, BLUE)])
    assert not later.cut and positions(later) == [240, 40]


def test_horizontal_recovery_requires_visible_face(step):
    tracker, update = step
    update(0, [(40, BLUE), (240, RED)])
    image = scene([], BLUE)
    box = np.array([40, 40, 120, 50])
    joints = np.ones((17, 3))
    joints[:, :2] = [60, 60]
    joints[11:13, 0] = 120
    people = [(box, joints, 0.95)]
    assert positions(tracker.update(Frame(5, image), people=people)) == [40, None]
    joints[0, 2] = 0.2
    assert positions(tracker.update(Frame(10, image), people=people)) == [None, None]


def test_contact_is_separate_from_identities_and_clears(step):
    from ufc_analyzer.vision.pipeline import _pack, _unpack

    tracker, update = step
    update(0, [(40, BLUE), (240, RED)])
    image = scene([], REF)
    people = []
    for x in (100, 125):
        joints = np.ones((17, 3))
        joints[:, :2] = [x + 30, 60]
        joints[[6, 12], 0] += 25
        people.append((np.array([x, 20, 100, 120]), joints, 0.95))
    tracks = tracker.update(Frame(5, image), people=people)
    assert tracker.contact == (100, 20, 125, 120)
    row = _pack(tracks, 0, tracker.contact)
    assert tuple(row["contact"]) == tracker.contact
    assert positions(_unpack(row)) == [None, None]
    tracker.update(Frame(10, image), people=[people[0]] * 2)
    assert tracker.contact is None
