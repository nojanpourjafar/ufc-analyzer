"""Edge cases for tracking, contact, feature windows, cache keys and the score bug.

Each test pins one boundary or one mix-up (slot order, seconds vs frames, elapsed vs left) that a
small edit to the vision code would otherwise slip past. Inputs are tiny synthetic tracks and frames.
"""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ufc_analyzer.inplay_risk import ACTIONS, ROUND
from ufc_analyzer.vision import broadcast, pipeline
from ufc_analyzer.vision import fight_state as fs
from ufc_analyzer.vision.contact import ContactTracker, hsv_bins, shorts_signature
from ufc_analyzer.vision.contact_features import window_features
from ufc_analyzer.vision.pose import PoseTracker, _appearance, contact_region, detections
from ufc_analyzer.vision.types import Body, ContactRegion, Danger, Frame, Perception, Tracks

cv2 = pytest.importorskip("cv2")
LOST = Body("lost", None, None, 0.0)
BLUE, RED, GREEN = (230, 10, 10), (10, 10, 230), (10, 230, 10)
SIZE = (640, 360)


def tracked(box, conf=0.95):
    return Body("tracked", tuple(map(float, box)), None, conf)


# --- contact tracker: thresholds, expiry, far-apart and weak detections ---------------------------


def test_iou_of_exactly_055_counts_as_touching():
    big, small = tracked((100, 20, 200, 100)), tracked((100, 20, 110, 100))  # 11000 / 20000
    result = ContactTracker().update(Tracks(0, (big, small), False), size=SIZE)
    assert result.contact is not None and result.contact.members == 2


def test_iou_of_exactly_02_is_not_apart():
    a, b = tracked((100, 20, 100, 100)), tracked((150, 20, 200, 100))  # 5000 / 25000, centres 100 apart
    tracker = ContactTracker()
    assert tracker.update(Tracks(0, (LOST, LOST), False), overlap_box=(100, 20, 200, 100), size=SIZE).contact
    for t in range(1, 9):
        assert tracker.update(Tracks(t, (a, b), False), size=SIZE).contact is not None


def test_close_centres_are_not_a_separation_even_without_overlap():
    a, b = tracked((100, 20, 36, 120)), tracked((130, 20, 36, 120))  # iou 0.09 but centres 0.25 heights apart
    tracker = ContactTracker()
    assert tracker.update(Tracks(0, (LOST, LOST), False), overlap_box=(100, 20, 66, 120), size=SIZE).contact
    for t in range(1, 9):
        assert tracker.update(Tracks(t, (a, b), False), size=SIZE).contact is not None


def test_far_pair_at_exactly_the_confidence_floor_ends_contact_at_once():
    near, far = tracked((40, 20, 36, 120)), tracked((240, 20, 36, 120), conf=0.75)
    tracker = ContactTracker()
    tracker.update(Tracks(0, (LOST, LOST), False), overlap_box=(40, 20, 100, 120), size=SIZE)
    assert tracker.update(Tracks(1, (near, far), False), size=SIZE).contact is None


def test_weak_far_body_leaves_the_region_unchanged():
    left, weak = tracked((40, 20, 36, 120)), tracked((240, 20, 36, 120), conf=0.6)
    tracker = ContactTracker()
    tracker.update(Tracks(0, (LOST, LOST), False), overlap_box=(40, 20, 100, 120), size=SIZE)
    before = tracker.update(Tracks(1, (left, LOST), False), size=SIZE).contact.box
    assert tracker.update(Tracks(2, (left, weak), False), size=SIZE).contact.box == before


def test_distant_lone_body_cannot_move_the_region():
    tracker = ContactTracker()
    first = tracker.update(Tracks(0, (tracked((40, 20, 36, 120)), LOST), False), size=SIZE)
    again = tracker.update(Tracks(1, (tracked((400, 20, 36, 120)), LOST), False), size=SIZE)
    assert again.contact.box == first.contact.box and again.contact.members == 0


def test_single_body_region_is_padded_by_half_its_longer_side():
    result = ContactTracker().update(Tracks(0, (tracked((100, 50, 40, 120)), LOST), False), size=SIZE)
    # 0.5 * 120 = 60 each side, then the 20% / 10% region padding on the 160 x 240 box
    assert result.contact.box == pytest.approx((8, 0, 224, 253))


def test_carried_region_expires_after_exactly_ten_empty_seconds():
    def run(gap):
        tracker = ContactTracker()
        tracker.update(Tracks(0, (LOST, LOST), False), overlap_box=(100, 20, 100, 100), size=SIZE)
        assert tracker.update(Tracks(1, (LOST, LOST), False), size=SIZE).contact.members == 0
        return tracker.update(Tracks(1 + gap, (LOST, LOST), False), size=SIZE).contact

    assert run(9.9) is not None
    assert run(10) is None


def test_a_detection_restarts_the_empty_clock():
    tracker = ContactTracker()
    tracker.update(Tracks(0, (LOST, LOST), False), overlap_box=(100, 20, 100, 100), size=SIZE)
    tracker.update(Tracks(1, (LOST, LOST), False), size=SIZE)
    tracker.update(Tracks(5, (LOST, LOST), False), overlap_box=(100, 20, 100, 100), size=SIZE)
    # 12 s after the first empty sample but only 7 s after the last detection
    assert tracker.update(Tracks(12, (LOST, LOST), False), size=SIZE).contact is not None


# --- contact tracker: who is who after an exit ----------------------------------------------------

LEFT_X, RIGHT_X = 40, 118


def fighter(x):
    joints = np.tile([x + 18, 60, 0.95], (17, 1))
    joints[[5, 6, 11, 12], 0] = [x + 11, x + 25, x + 11, x + 25]
    joints[[5, 6, 11, 12], 1] = [45, 45, 82, 82]
    return Body("tracked", (x, 20, 36, 120), joints, 0.95)


LEFT, RIGHT = fighter(LEFT_X), fighter(RIGHT_X)


def shorts_image(left, right):
    """Each argument is a colour or mix(colour, other, share): `share` of the shorts patch is `colour`."""
    frame = np.zeros((160, 320, 3), np.uint8)
    for x, spec in ((LEFT_X, left), (RIGHT_X, right)):
        colour, other, share = spec[1:] if len(spec) == 4 else (spec, spec, 1.0)
        patch = np.full((10, 10, 3), other, np.uint8)
        patch.reshape(-1, 3)[: round(100 * share)] = colour
        frame[82:92, x + 13 : x + 23] = patch
    return frame


def mix(colour, other, share):
    return ("mix", colour, other, share)


def learn(tracker):
    tracker.update(Tracks(0, (LEFT, RIGHT), False), shorts_image(BLUE, RED))


def exit_contact(tracker, image, t0=1):
    big = (fighter(96), fighter(117))
    tracker.update(
        Tracks(t0, tuple(Body("tracked", (b.box[0], 20, 80, 120), b.joints, 0.95) for b in big), False),
        size=(320, 160),
    )
    for t in range(t0 + 1, t0 + 6):
        result = tracker.update(Tracks(t, (LEFT, RIGHT), False), image)
    return result


def test_the_first_clearly_apart_view_teaches_identity_and_the_region_keeps_it():
    tracker = ContactTracker()
    learn(tracker)
    assert tracker.identity == (0, 1)
    result = tracker.update(Tracks(1, (LOST, LOST), False), overlap_box=(96, 20, 80, 120), size=(320, 160))
    assert result.contact.identity == (0, 1)


def test_exit_with_a_hesitant_fighter_needs_the_entry_side_to_agree():
    # Left fighter is clearly blue; the right one is 59% red: margin 0.18, between 0.15 and 0.20.
    agree = ContactTracker()
    learn(agree)
    assert exit_contact(agree, shorts_image(BLUE, mix(RED, BLUE, 0.59))).contact is None
    assert agree.identity == (0, 1)
    # Swapped sides contradict where they entered, so the same 0.18 margin is not enough.
    flipped = ContactTracker()
    learn(flipped)
    exit_contact(flipped, shorts_image(RED, mix(BLUE, RED, 0.59)))
    assert flipped.identity is None


def test_exit_abstains_when_one_fighter_is_a_toss_up():
    tracker = ContactTracker()
    learn(tracker)
    exit_contact(tracker, shorts_image(BLUE, mix(RED, BLUE, 0.55)))  # margin 0.1 on the right fighter
    assert tracker.identity is None


def test_exit_abstains_when_neither_signature_is_close():
    close, odd = ContactTracker(), ContactTracker()
    learn(close)
    learn(odd)
    # the right fighter leans red by 0.4 or 0.3 but is mostly neither colour
    exit_contact(close, shorts_image(BLUE, mix(RED, GREEN, 0.4)))
    exit_contact(odd, shorts_image(BLUE, mix(RED, GREEN, 0.3)))
    assert close.identity == (0, 1) and odd.identity is None


def test_swapped_exit_flips_the_entry_side_for_the_next_contact():
    tracker = ContactTracker()
    learn(tracker)
    exit_contact(tracker, shorts_image(RED, BLUE))
    assert tracker.identity == (1, 0)
    # They have not moved: the red fighter (slot 1) still stands left, so a 0.18 lean agrees now.
    exit_contact(tracker, shorts_image(RED, mix(BLUE, RED, 0.59)), t0=10)
    assert tracker.identity == (1, 0)


def test_swapped_sightings_never_overwrite_what_the_tracker_learned():
    tracker = ContactTracker()
    learn(tracker)
    tracker.identity = None  # an abstaining exit
    for t in range(1, 11):
        tracker.update(Tracks(t, (LEFT, RIGHT), False), shorts_image(RED, BLUE))
    assert exit_contact(tracker, shorts_image(BLUE, RED), t0=20) and tracker.identity == (0, 1)


# --- shorts patch ---------------------------------------------------------------------------------


def hist_bin(bgr):
    h, s, v = hsv_bins(np.array([[bgr]], np.uint8))
    return int(h[0, 0]), int(s[0, 0]), int(v[0, 0])


def test_dark_and_grey_pixels_ignore_unstable_hue_and_saturation():
    assert hist_bin((20, 0, 0)) == (0, 0, 0)  # deep blue-black: saturation is noise
    assert hist_bin((100, 110, 105))[:2] == (0, 0)  # grey: hue is noise
    assert hist_bin((230, 10, 10))[1] == 3  # real colours keep theirs


def test_shorts_patch_sits_below_the_hips_not_on_them():
    image = np.zeros((160, 320, 3), np.uint8)
    image[88:100, :] = RED  # rows below the hip line only: 4 of the patch's 10 rows
    sig = shorts_signature(image, LEFT)
    assert sig is not None and sig.max() == pytest.approx(0.6)


def test_shorts_signature_needs_confident_hips_and_an_in_frame_patch():
    image = np.zeros((160, 320, 3), np.uint8)
    weak = fighter(40)
    weak.joints[11:13, 2] = 0.3
    assert shorts_signature(image, weak) is None
    low = fighter(40)
    low.joints[11:13, 1] = 200  # below a 160-row frame, though inside a 320-column one
    assert shorts_signature(image, low) is None
    assert shorts_signature(None, LEFT) is None


# --- window features ------------------------------------------------------------------------------


def joints_with(conf, ys):
    j = np.zeros((17, 3))
    j[:, 1], j[:, 2] = ys, conf
    return j


def region(box, members=2, identity=None):
    return ContactRegion(tuple(map(float, box)), 0.0, members, identity)


def test_window_is_open_at_the_start_and_closed_at_the_end():
    tracks = [
        Tracks(6.0, (LOST, LOST), True),
        Tracks(7.0, (LOST, LOST), False),
        Tracks(10.0, (LOST, LOST), False),
        Tracks(11.0, (LOST, LOST), True),
    ]
    shared, _, _, ok = window_features(tracks, 10.0)
    assert ok and shared[2] == 0.0  # only t = 7 and t = 10 count
    assert window_features(tracks, 5.0)[3] is False


def test_shared_features_are_fractions_and_per_second_rates():
    half = np.full(17, 0.9)
    half[:8] = 0.2  # fewer than half the joints confident: 9 of 17
    both = (Body("tracked", (0, 0, 20, 100), joints_with(half, 50), 0.9), tracked((100, 0, 50, 100)))
    tracks = [
        Tracks(1.0, both, False),
        Tracks(1.5, (tracked((0, 0, 20, 100)), LOST), False),
        Tracks(2.0, (LOST, LOST), False, region((0, 0, 200, 100), 2, (0, 1))),
        Tracks(2.5, (LOST, LOST), False, region((10, 0, 200, 100), 2, (0, 1))),
        Tracks(3.0, (LOST, LOST), False, region((10, 0, 200, 200), 0, None)),
        Tracks(3.5, (LOST, LOST), True),
    ]
    shared, _, _, ok = window_features(tracks, 4.0)
    assert ok
    assert shared[0] == pytest.approx(3 / 6)  # contact_frac
    assert shared[1] == pytest.approx(1 / 6)  # both tracked
    assert shared[2] == pytest.approx(1 / 6)  # cut
    assert shared[3] == pytest.approx(math.log(2) * 2 / 3)  # mean log width / height
    assert shared[4] == pytest.approx(4 / 3)  # mean members, not the largest
    assert shared[5] == pytest.approx(0.35)  # (10 / 0.5 / 100 + 50 / 0.5 / 200) / 2 per second of height
    assert shared[6] == pytest.approx(np.std(np.log([100, 100, 200])))
    assert shared[7] == pytest.approx(2 / 3)  # identity known
    assert shared[8] == pytest.approx((9 / 17) / 2 / 6)  # joint_frac: one body of two, 9 of 17 sure


def test_zero_width_regions_are_left_out_of_shape_and_speed():
    tracks = [
        Tracks(1.0, (LOST, LOST), False, region((0, 0, 0, 100))),
        Tracks(2.0, (LOST, LOST), False, region((5, 0, 0, 100))),
    ]
    shared = window_features(tracks, 2.0)[0]
    assert shared[0] == 1.0 and shared[3] == shared[5] == shared[6] == 0.0


def test_fighter_vectors_follow_their_slot_and_use_the_pair_as_the_reference():
    sure = np.full(17, 0.9)
    sure[8:] = 0.3  # 8 of 17 confident, at y = 75; the unsure ones sit at y = 25
    ys = np.where(sure > 0.5, 75.0, 25.0)

    def pair(x0, x1):
        return (
            Body("tracked", (x0, 0, 20, 100), joints_with(sure, ys), 0.9),
            tracked((x1, 10, 50, 80)),
        )

    tracks = [
        Tracks(1.0, pair(0, 100), False),
        Tracks(1.5, pair(10, 100), False),
        Tracks(2.0, (LOST, tracked((100, 10, 50, 80))), False),
    ]
    _, a, b, ok = window_features(tracks, 2.0)
    assert ok
    # reference = union of the two boxes = (0, 0, 150, 100): centre y 50, height 100
    assert a[0] == pytest.approx(2 / 3)  # tracked 2 of 3 samples
    assert a[1] == pytest.approx(8 / 17)
    assert a[2] == pytest.approx(0.25)  # confident joints at y 75 are 0.25 below the centre
    assert a[3] == pytest.approx(1.0)
    assert a[4] == pytest.approx(math.log(20 / 100))
    assert a[5] == pytest.approx(10 / 0.5 / 100)  # moved 10 px in half a second, per reference height
    assert b[0] == pytest.approx(2 / 3)  # with slot 0 lost there is no pair to measure against
    assert b[1] == 0.0
    assert b[2] == pytest.approx(0.0)  # no joints: its box centre (y = 50) sits on the pair's centre
    assert b[3] == pytest.approx(0.8) and b[4] == pytest.approx(math.log(50 / 80))
    assert b[5] == 0.0


def test_no_joints_use_the_box_centre_relative_to_the_pair():
    tracks = [Tracks(1.0, (tracked((0, 0, 20, 100)), tracked((100, 40, 50, 60))), False)]
    _, a, b, _ = window_features(tracks, 1.0)
    assert a[2] == pytest.approx(0.0) and b[2] == pytest.approx(0.2)  # box centres 50 and 70 vs 50
    assert b[3] == pytest.approx(0.6)


def test_contact_region_is_the_reference_when_bodies_are_tracked_inside_it():
    tracks = [
        Tracks(1.0, (tracked((0, 0, 20, 50)), tracked((100, 0, 50, 100))), False, region((0, 0, 300, 200)))
    ]
    a = window_features(tracks, 1.0)[1]
    assert a[3] == pytest.approx(50 / 200) and a[2] == pytest.approx((25 - 100) / 200)


def test_repeated_timestamps_do_not_make_infinite_speeds():
    tracks = [
        Tracks(1.0, (tracked((0, 0, 20, 100)), tracked((100, 0, 50, 100))), False),
        Tracks(1.0, (tracked((30, 0, 20, 100)), tracked((100, 0, 50, 100))), False),
        Tracks(2.0, (tracked((30, 0, 20, 100)), tracked((100, 0, 50, 100))), False),
    ]
    a = window_features(tracks, 2.0)[1]
    assert np.isfinite(a).all() and a[5] == pytest.approx(0.0)


# --- cache keys and replay ------------------------------------------------------------------------


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("model").write_bytes(b"model")
    return tmp_path


def test_cache_key_changes_with_every_input(workdir):
    base = ("abc", "model", 5, [[1, 2, 3, 4], [5, 6, 7, 8]])
    paths = {pipeline._cache(*base)[0]}
    for other in (
        ("abd", "model", 5, base[3]),
        ("abc", "model", 6, base[3]),
        ("abc", "model", None, base[3]),
        ("abc", "model", 5, [[1, 2, 3, 4], [5, 6, 7, 9]]),
    ):
        paths.add(pipeline._cache(*other)[0])
    paths.add(pipeline._cache(*base, live=[[0, 9]])[0])
    paths.add(pipeline._cache(*base, boxes_at=4)[0])
    paths.add(pipeline._cache(*base, live=[[0, 9]], boxes_at=4)[0])
    Path("other").write_bytes(b"other model")
    paths.add(pipeline._cache("abc", "other", 5, base[3])[0])
    assert len(paths) == 9


@pytest.mark.parametrize("bad", ["empty", "dtype"])
def test_cache_with_the_right_key_but_unusable_rows_is_rejected(workdir, bad):
    path, key, _ = pipeline._cache("abc", "model", 5, [[1, 2, 3, 4]] * 2)
    rows = np.zeros(0, pipeline.POSE_ROW) if bad == "empty" else np.arange(3.0)
    pipeline._save_cache(path, key, rows)
    with pytest.raises(ValueError, match="Stale"):
        pipeline._cache("abc", "model", 5, [[1, 2, 3, 4]] * 2)


def test_contact_identity_zero_one_survives_the_cache():
    track = Tracks(2.0, (LOST, LOST), False, ContactRegion((0, 12, 80, 60), 1.0, 2, (0, 1)))
    assert pipeline._unpack(pipeline._pack(track, 3)) == track


def test_pack_keeps_slot_order_and_cut_flag():
    bodies = (tracked((1, 2, 3, 4), 0.6), tracked((5, 6, 7, 8), 0.7))
    row = pipeline._pack(Tracks(1.5, bodies, True), 7)
    assert row["boxes"][0].tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]][0] and row["confidence"].tolist() == [
        0.6,
        0.7,
    ]
    assert bool(row["cut"]) and int(row["dropped"]) == 7


class StubTracker:
    def __init__(self, boxes, model):
        self.calls = []

    def update_live(self, frame, live):
        self.calls.append(frame.t)
        return Tracks(frame.t, (LOST, LOST), False)


SEEKS = []


class StubCapture:
    def get(self, prop):
        return 30

    def set(self, prop, ms):
        SEEKS.append(ms)
        return True

    def read(self):
        return True, np.zeros((360, 640, 3), np.uint8)

    def release(self):
        pass


def test_round_cache_seeks_in_milliseconds_and_counts_dropped_frames(workdir, monkeypatch):
    import shutil

    SEEKS.clear()
    monkeypatch.setattr(pipeline, "PoseTracker", StubTracker)
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: StubCapture())
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=15 * 2**30))
    item = {"sha256": "abc", "boxes": [[1, 2, 3, 4], [5, 6, 7, 8]], "live": [[0, 10]]}
    path = pipeline.cache_rounds(item, "clip.mp4", "model")
    assert SEEKS == [t * 1000 for t in (3, 6, 7)]
    with np.load(path) as cache:
        assert cache["rows"]["t"].tolist() == [3, 6, 7]
        assert cache["rows"]["dropped"].tolist() == [90 - 0, 180 - 1, 210 - 2]


def test_every_round_samples_three_seconds_in(workdir, monkeypatch):
    import shutil

    monkeypatch.setattr(pipeline, "PoseTracker", StubTracker)
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: StubCapture())
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=15 * 2**30))
    item = {"sha256": "abc", "boxes": [[1, 2, 3, 4], [5, 6, 7, 8]], "live": [[0, 10], [20, 30]]}
    with np.load(pipeline.cache_rounds(item, "clip.mp4", "model")) as cache:
        assert cache["rows"]["t"].tolist() == [3, 6, 7, 23, 26, 27]  # each round gets its +3 s window


# --- run(): clock, rate cap, validation -----------------------------------------------------------

BOXES = [[40, 20, 32, 120], [240, 20, 32, 120]]


class Session:
    def run(self, outputs, inputs):
        xs = (40, 240)
        dets = [[2 * x, 200, 2 * x + 64, 440, 0.95] for x in xs]
        joints = [[[2 * x + 32, 210 + 12 * i, 0.9] for i in range(17)] for x in xs]
        return np.array([dets], np.float32), np.array([joints], np.float32)


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=lambda *a, **kw: Session())
    )


@pytest.fixture
def clip(workdir):
    path = Path("clip.avi")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 160))
    image = np.zeros((160, 320, 3), np.uint8)
    image[20:140, 40:72] = BLUE
    image[20:140, 240:272] = RED
    for _ in range(4):
        writer.write(image)
    writer.release()
    return path


def test_replay_reports_the_recorded_times_and_a_rate_above_the_source_is_capped(clip, session):
    first = list(pipeline.run(clip, BOXES, pose="model", fps=5))
    replay = list(pipeline.run(clip, BOXES, pose="model", fps=5))
    assert [r["t"] for r in first] == [0, 0.2] == [r["t"] for r in replay]
    cap = cv2.VideoCapture(str(clip))
    try:
        assert cap.get(cv2.CAP_PROP_FPS) == 10
    finally:
        cap.release()
    list(pipeline.run(clip, BOXES, pose="model", fps=50, overlay="fast.avi"))
    out = cv2.VideoCapture("fast.avi")
    try:
        assert out.get(cv2.CAP_PROP_FPS) == 10 and out.get(cv2.CAP_PROP_FRAME_COUNT) == 4
    finally:
        out.release()


def test_zero_fps_is_refused(clip, session):
    with pytest.raises(ValueError, match="positive finite"):
        list(pipeline.run(clip, BOXES, pose="model", fps=0))


def test_stage_times_are_reported_in_milliseconds(clip, session, monkeypatch):
    ticks = iter(0.002 * k for k in range(1000))
    monkeypatch.setattr(pipeline, "perf_counter", lambda: next(ticks))
    row = next(iter(pipeline.run(clip, BOXES, pose="model")))
    assert row["stage_ms"] == {k: pytest.approx(2.0) for k in ("tracker", "perceiver", "danger", "state")}
    json.dumps(row)


# --- score bug ------------------------------------------------------------------------------------


def stub_glyphs(monkeypatch, labels):
    monkeypatch.setattr(
        broadcast, "clock_glyphs", lambda gray, bug: [(i, np.zeros(1)) for i in range(len(labels))]
    )
    queue = iter(labels)
    monkeypatch.setattr(broadcast, "classify", lambda vec, templates, prefix: next(queue))


BUG = ("ufc", 10, 10, 1.0)


def test_clock_reads_minutes_tens_and_ones(monkeypatch):
    stub_glyphs(monkeypatch, [("4", 0.1), ("5", 0.1), ("9", 0.1)])
    assert broadcast.read_clock(None, BUG, {"x": 1}) == 299.0


@pytest.mark.parametrize(
    "labels",
    [
        [("4", 0.1)] * 4,  # a fourth glyph is not a clock
        [("4", 0.1)] * 2,
        [("4", 0.1), ("5", 0.1), ("9", 0.36)],  # one blurry digit
        [("0", 0.1), ("6", 0.1), ("0", 0.1)],  # 60 seconds is not a clock reading
        [("5", 0.1), ("0", 0.1), ("1", 0.1)],  # 301 s is more than a round
    ],
)
def test_clock_rejects_unreadable_or_impossible_values(monkeypatch, labels):
    stub_glyphs(monkeypatch, labels)
    assert broadcast.read_clock(None, BUG, {"x": 1}) is None


def test_clock_accepts_a_glyph_exactly_at_the_distance_limit(monkeypatch):
    stub_glyphs(monkeypatch, [("0", 0.35), ("3", 0.35), ("0", 0.35)])
    assert broadcast.read_clock(None, BUG, {"x": 1}) == 30.0


def test_bug_clock_left_becomes_elapsed():
    assert broadcast.Bug(True, 2, 240.0).elapsed() == 60.0
    assert broadcast.Bug(True, 1, 0.0).elapsed() == 300.0
    assert broadcast.Bug(True, 1, 240.0).elapsed(round_seconds=180) == -60.0
    assert broadcast.Bug(True, 1, None).elapsed() is None


def round_read(monkeypatch, bars, vec, answer):
    monkeypatch.setattr(broadcast, "badge", lambda gray, bug: (None, None, bars))
    monkeypatch.setattr(broadcast, "badge_glyph", lambda gray, bug: vec)
    monkeypatch.setattr(broadcast, "classify", lambda *a: answer)
    return broadcast.read_round(None, BUG, {"x": 1})


def test_round_is_the_finished_round_pips_plus_one_and_must_match_the_digit(monkeypatch):
    one = np.zeros(1)
    assert round_read(monkeypatch, 2, one, ("3", 0.1)) == 3
    assert round_read(monkeypatch, 2, one, ("2", 0.1)) is None  # digit disagrees with the pips
    assert round_read(monkeypatch, 2, one, ("3", 0.36)) is None  # digit too blurry to confirm
    assert round_read(monkeypatch, 2, one, ("3", 0.35)) == 3


def test_blank_badge_falls_back_to_the_pips_up_to_round_five(monkeypatch):
    assert round_read(monkeypatch, 0, None, None) == 1
    assert round_read(monkeypatch, 4, None, None) == 5
    assert round_read(monkeypatch, 5, None, None) is None


def test_old_style_pips_stop_at_the_first_unlit_one():
    gray = np.zeros((120, 400), np.uint8)
    bug = ("ufcp", 100, 20, 1.0)
    for i in (0, 2):  # first lit, second dark, third lit again
        gray[58:62, 83 + 35 * i : 110 + 35 * i] = 255
    assert broadcast.pip_round(gray, bug) == 1
    assert broadcast.pip_round(np.zeros((120, 400), np.uint8), bug) is None
    assert broadcast.pip_round(gray, ("ufc", 100, 20, 1.0)) is None


def test_logo_is_searched_only_in_the_lower_half():
    rng = np.random.default_rng(3)
    logo = rng.integers(0, 255, (12, 20), dtype=np.uint8)
    templates = {f"logo_{name}": logo for name in broadcast.LAYOUTS}
    gray = rng.integers(0, 255, (200, 300), dtype=np.uint8)
    gray[10:22, 30:50] = logo
    assert broadcast.find_bug(gray, templates) is None
    gray[150:162, 30:50] = logo
    found = broadcast.find_bug(gray, templates)
    assert found[1:3] == (30, 150) and found[3] > 0.99


def fake_names(monkeypatch, left, right):
    monkeypatch.setattr(broadcast, "read_name", lambda gray, bug, side, templates=None: (left, right)[side])


def test_names_pair_up_by_the_better_reading_and_need_a_clear_lead(monkeypatch):
    fighters = ("Alex Jones", "Brian Smith")
    fake_names(monkeypatch, "JONES", "SMITH")
    assert broadcast.match_names(None, BUG, fighters) == fighters
    fake_names(monkeypatch, "SMITH", "JONES")
    assert broadcast.match_names(None, BUG, fighters) == fighters[::-1]
    fake_names(monkeypatch, "JONES", "XXXXX")  # only one side reads: not enough
    assert broadcast.match_names(None, BUG, fighters) == (None, None)
    fake_names(monkeypatch, "SMITH", "SMITH")
    assert broadcast.match_names(None, BUG, ("A Smith", "B Smith")) == (None, None)  # a dead heat


def test_a_lone_visible_ankle_is_enough_for_a_live_shot():
    joints = np.zeros((17, 3))
    joints[15, 2] = 0.9
    image = np.zeros((360, 640, 3), np.uint8)
    assert broadcast.live_shot(5, [[0, 10]], image, [((100, 20, 60, 200), joints, 0.9)])
    assert not broadcast.live_shot(5, [[0, 10]], image, [((100, 20, 60, 200), np.zeros((17, 3)), 0.9)])


# --- fight state ----------------------------------------------------------------------------------

W = fs.load_weights()
A = np.array([1600, 0.7, 0.2, 0.1, 0.3, 0.1])
B = np.array([1500, 0.6, 0.1, 0.2, 0.2, 0.1])
ROUNDS = [np.array([1, 30, 40, 1, 2, 0, 60.0]), np.array([0, -20, -15, 0, -1, 1, -40.0])]


def play(kind, rnd, left, ident):
    return {"id": ident, "type": {"text": kind}, "period": {"number": rnd}, "clock": {"value": left}}


def test_play_events_use_elapsed_active_seconds_and_keep_round_edges():
    kind = ACTIONS[1]
    items = [
        play(kind, 2, 100, "a"),
        play(kind, 1, ROUND, "start"),  # the first second of the fight
        play(kind, 1, 0, "end"),  # the last second of a round
        play(kind, 1, 50, "dup"),
        play(kind, 1, 50, "dup"),  # the same play listed twice
        play(kind, 0, 50, "no-round"),
        play(kind, 1, ROUND + 1, "past-end"),
        play("foul", 1, 50, "other"),
    ]
    assert fs.play_events(items) == [(0.0, kind), (250.0, kind), (ROUND, kind), (500.0, kind)]


def test_in_round_inputs_count_events_up_to_now_and_the_last_minute():
    kind = ACTIONS[0]
    events = [(100.0, kind), (140.0, kind), (200.0, kind)]
    u = fs.in_round_inputs(events, 200.0)
    assert u[0] == pytest.approx(200 / ROUND)
    assert u[1] == 1  # only 200: an event exactly 60 s back is outside the last minute
    assert u[1 + len(ACTIONS)] == 3
    assert fs.in_round_inputs(events, 199.0)[1 + len(ACTIONS)] == 2
    assert fs.in_round_inputs(events, 460.0)[0] == pytest.approx(160 / ROUND)


PERC = Perception(0.0, "unknown", 0.0, None, ({}, {}))
DANGER = Danger(0.0, 60.0, None, None, None)


def at(model, rnd, clock):
    return model.update(Frame(0.0, np.zeros((1, 1, 3)), rnd, clock), PERC, DANGER)


def fight(rounds=()):
    m = fs.StateModel(W)
    m.start(A, B, 5)
    for r in rounds:
        m.complete_round(r)
    return m


def test_momentum_anchor_at_exactly_sixty_seconds_before_now():
    m = fight()
    at(m, 1, 180.0)
    p0 = at(m, 1, 240.0).win[0]
    m.complete_round(ROUNDS[0])
    now = at(m, 2, 0.0)
    assert now.momentum == pytest.approx(now.win[0] - p0)


def test_momentum_ignores_an_anchor_older_than_seventy_five_seconds():
    m = fight()
    at(m, 1, 100.0)
    m.complete_round(ROUNDS[0])
    assert at(m, 2, 0.0).momentum is None


def test_repeating_a_clock_value_keeps_the_history():
    m = fight()
    at(m, 1, 0.0)
    assert at(m, 1, 60.0).momentum == pytest.approx(0.0)
    assert at(m, 1, 60.0).momentum == pytest.approx(0.0)


def test_only_the_last_three_round_reasons_are_listed():
    m = fight([ROUNDS[0], ROUNDS[1], ROUNDS[0], ROUNDS[1]])
    reasons = " ".join(at(m, 5, 0.0).reasons)
    assert "round 4" in reasons and "round 2" in reasons and "round 1 " not in reasons


# --- pose tracker: slot assignment, detections, live shots ----------------------------------------


def person(x, y=20, w=32, h=120, score=0.95, conf=0.9, spread=0):
    """One detection in image pixels: torso joints (5, 6, 11, 12) sit at 32% and 69% of the height."""
    joints = np.zeros((17, 3))
    joints[:, 0], joints[:, 1], joints[:, 2] = x + w / 2, y + h * (np.arange(17) + 0.5) / 17, conf
    joints[[5, 11], 0] -= spread
    joints[[6, 12], 0] += spread
    return np.array([x, y, w, h], float), joints, score


def scene(people, background=0):
    image = np.full((160, 320, 3), background, np.uint8)
    for x, colour, *rest in people:
        y, h = rest or (20, 120)
        image[y : y + h, x : x + 32] = colour
    return image


class Scripted:
    """An RTMO stand-in whose answer is set per call, in image pixels."""

    def __init__(self):
        self.people = []

    def run(self, outputs, inputs):
        dets, joints = [], []
        for box, j, score in self.people:
            x, y, w, h = box
            dets.append([2 * x, 2 * y + 160, 2 * (x + w), 2 * (y + h) + 160, score])
            joints.append(np.c_[2 * j[:, 0], 2 * j[:, 1] + 160, j[:, 2]])
        shape = (1, len(dets))
        return (
            np.array(dets, np.float32).reshape(*shape, 5),
            np.array(joints, np.float32).reshape(*shape, 17, 3),
        )


@pytest.fixture
def rtmo(monkeypatch):
    model = Scripted()
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=lambda *a, **kw: model))
    return model


@pytest.fixture
def tracker(rtmo):
    t = PoseTracker(BOXES, "model")
    t._track(Frame(0.0, scene([(40, BLUE), (240, RED)])), [person(40), person(240)])
    return t


def xs(tracks):
    return [b.box[0] if b.box else None for b in tracks.bodies]


def test_detections_drop_non_finite_low_score_and_tiny_boxes(rtmo):
    image = scene([])
    rtmo.people = [person(40, score=0.349), person(100, score=0.35), person(160, w=7), person(220, w=8)]
    nan_point, nan_score = person(10, w=40), person(60, w=40)
    nan_point[1][3, 0] = np.nan
    rtmo.people += [nan_point, (nan_score[0], nan_score[1], np.nan)]
    kept = [float(box[0]) for box, _, _ in detections(rtmo, image)]
    assert kept == [100.0, 220.0]


def test_a_keypoint_with_nan_is_dropped_not_read_as_zero(rtmo):
    bad = person(40)
    bad[1][0, 1] = np.nan
    rtmo.people = [bad]
    assert list(detections(rtmo, scene([]))) == []


def test_overlapping_detections_keep_the_most_confident_one(tracker):
    people = [person(46, score=0.5), person(40, score=0.9), person(240)]
    tracks = tracker._track(Frame(0.1, scene([(40, BLUE), (46, BLUE), (240, RED)])), people)
    assert xs(tracks) == [40, 240]


def test_two_detections_of_one_body_do_not_make_it_ambiguous(tracker):
    twin = (np.array([40, 20, 32, 100.0]), person(40)[1], 0.8)  # the same body, a slightly shorter box
    people = [person(40, score=0.9), twin, person(240)]
    assert xs(tracker._track(Frame(0.1, scene([(40, BLUE), (240, RED)])), people)) == [40, 240]


def test_a_jump_past_eight_tenths_of_a_height_is_not_the_same_fighter(tracker):
    jumped = (np.array([148, 20, 32, 120.0]), person(40)[1], 0.95)  # 0.9 heights away, skeleton unmoved
    tracks = tracker._track(Frame(0.1, scene([(40, BLUE), (240, RED)])), [jumped, person(240)])
    assert xs(tracks) == [None, 240]
    near = (np.array([130, 20, 32, 120.0]), person(40)[1], 0.95)  # 0.75 heights: still plausible
    assert xs(tracker._track(Frame(0.2, scene([(40, BLUE), (240, RED)])), [near, person(240)]))[0] == 130


def test_a_clear_colour_change_at_the_same_spot_is_not_the_same_fighter(tracker):
    # shorts and torso both 140 off in blue (0.55 of full scale): nearer than "missing", still refused
    swapped = scene([(40, (90, 10, 10)), (240, RED)])
    assert xs(tracker._track(Frame(0.1, swapped), [person(40), person(240)])) == [None, 240]
    close = scene([(40, (150, 10, 10)), (240, RED)])  # 80 off: ordinary lighting drift
    assert xs(tracker._track(Frame(0.2, close), [person(40), person(240)])) == [40, 240]


def test_a_much_shorter_body_is_not_the_same_fighter(tracker):
    short = person(40, h=40)
    assert xs(tracker._track(Frame(0.1, scene([(40, BLUE, 20, 40), (240, RED)])), [short, person(240)])) == [
        None,
        240,
    ]


def test_velocity_is_forgotten_while_identities_are_being_reacquired(tracker):
    tracker._track(Frame(0.1, scene([(60, BLUE), (240, RED)])), [person(60), person(240)])
    assert tracker.velocity[0, 0] == pytest.approx(200)
    # a long gap forces re-identification: the old speed says nothing about where he is now
    tracker._track(Frame(5.0, scene([(100, BLUE), (240, RED)])), [person(100), person(240)])
    assert tracker.velocity[0, 0] == 0


def test_one_fighter_gone_for_over_a_second_forces_reidentification(tracker):
    for t in (0.5, 1.0):
        tracker._track(Frame(t, scene([(40, BLUE)])), [person(40)])
    # his corner-mate left a second and a half ago, so he may reappear anywhere
    tracks = tracker._track(Frame(1.5, scene([(40, BLUE), (140, RED)])), [person(40), person(140)])
    assert xs(tracks) == [40, 140]


def test_contact_makes_the_next_assignment_a_fresh_look(tracker):
    people = []
    for x in (100, 125):
        _, joints, _ = person(x, w=100)
        joints[[5, 11], 0] -= 12
        joints[[6, 12], 0] += 12
        people.append((np.array([x, 20, 100, 120.0]), joints, 0.95))
    tracks = tracker._track(Frame(0.5, scene([], GREEN)), people)
    assert tracks.contact is not None and tracker.reidentify


def torso_pair(overlap_offset, scores=(0.9, 0.9)):
    a = person(0, w=100, spread=10, score=scores[0])
    b = person(overlap_offset, w=100, spread=10, score=scores[1])
    b[1][:, 0] = a[1][:, 0] + 15  # joints a hand's width apart, as in a clinch
    return [a, b], np.full((160, 320, 3), 200, np.uint8)


def test_contact_region_needs_overlapping_confident_torsos():
    people, image = torso_pair(15)
    assert contact_region(image, people) == (0, 20, 115, 120)
    far, _ = torso_pair(70)  # same joints but the boxes barely touch
    assert contact_region(image, far) is None
    weak, _ = torso_pair(15, scores=(0.9, 0.4))
    assert contact_region(image, weak) is None


def test_unmatched_slot_with_two_tangled_bodies_still_reports_contact(tracker):
    people = [person(40)]
    for x in (130, 145):
        _, joints, _ = person(x, w=60, spread=10)
        people.append((np.array([x, 20, 60, 120.0]), joints, 0.9))
    tracks = tracker._track(Frame(0.1, scene([(40, BLUE), (130, GREEN), (145, GREEN)])), people)
    assert tracker.contact is not None and tracks.contact is not None


def test_low_confidence_far_body_does_not_join_the_contact_geometry(tracker):
    tracker.contacts.reset()
    people = [person(40), person(200, score=0.4)]
    tracks = tracker._track(Frame(0.1, scene([(40, BLUE), (200, GREEN)])), people)
    assert tracks.contact is not None and tracks.contact.members == 1


def test_small_and_dark_bodies_are_ignored_on_broadcast_shots(tracker):
    tracker.reidentify = True
    small = person(40, h=40)
    frame = Frame(0.2, scene([(40, BLUE, 20, 40)]))
    assert xs(tracker._track(frame, [small], broadcast=False))[0] == 40
    tracker.reidentify = True
    assert xs(tracker._track(Frame(0.3, scene([(40, BLUE, 20, 40)])), [small], broadcast=True)) == [
        None,
        None,
    ]


def test_dark_shirts_are_ignored_on_broadcast_shots(rtmo):
    dark = (10, 10, 10)
    t = PoseTracker(BOXES, "model")
    t._track(Frame(0.0, scene([(40, dark), (240, RED)])), [person(40), person(240)])
    t.reidentify = True
    frame = Frame(0.2, scene([(40, dark)]))
    assert xs(t._track(frame, [person(40)], broadcast=False))[0] == 40
    t.reidentify = True
    assert xs(t._track(Frame(0.3, scene([(40, dark)])), [person(40)], broadcast=True)) == [None, None]


def test_update_live_skips_replays_and_forgets_contact_continuity(tracker, rtmo):
    tracker.contacts.since, tracker.contacts.box = 3.0, (0, 0, 10, 10)
    rtmo.people = [person(40), person(240)]
    assert tracker.update_live(Frame(50.0, scene([(40, BLUE), (240, RED)])), [[0, 10]]) is None
    assert tracker.contacts.since is None and tracker.contacts.box is None and tracker.reidentify


def test_update_live_keeps_an_empty_frame_inside_a_round_but_not_at_its_end(tracker, rtmo):
    rtmo.people = []
    assert tracker.update_live(Frame(5.0, scene([])), [[0, 10]]) is not None
    assert tracker.update_live(Frame(10.0, scene([])), [[0, 10]]) is None


# --- reid thresholds, one candidate at a time -----------------------------------------------------


def with_colours(tracker, slot0, slot1):
    tracker.colours = np.array([slot0, slot1], float)
    tracker.reidentify = True
    tracker.shape = (160, 320, 3)


def candidate(colour, **kw):
    box, joints, score = person(40, **kw)
    return box, joints, score, np.array(colour, float)


def assign(tracker, *people):
    return tracker._assign(list(people), 1.0)


def test_reid_needs_the_shorts_to_clearly_beat_the_other_fighters(tracker):
    # torso identical to slot 0; shorts 10 from slot 0 and 30 from slot 1: closer, but not by 32
    with_colours(tracker, [[0, 0, 0], [0, 0, 0]], [[250, 250, 0], [40, 0, 0]])
    assert assign(tracker, candidate([[0, 0, 0], [10, 0, 0]])) == (None, None)
    with_colours(tracker, [[0, 0, 0], [0, 0, 0]], [[250, 250, 0], [60, 0, 0]])
    assert assign(tracker, candidate([[0, 0, 0], [10, 0, 0]])) == (0, None)


def test_reid_needs_a_confident_detection(tracker):
    with_colours(tracker, [[0, 0, 0], [0, 0, 0]], [[250, 250, 0], [150, 0, 0]])
    assert assign(tracker, candidate([[0, 0, 0], [0, 0, 0]], score=0.6)) == (None, None)
    assert assign(tracker, candidate([[0, 0, 0], [0, 0, 0]], score=0.7)) == (0, None)


def test_reid_prefers_the_more_confident_of_two_equal_colour_matches(tracker):
    with_colours(tracker, [[0, 0, 0], [0, 0, 0]], [[250, 250, 0], [250, 0, 0]])
    low, high = candidate([[0, 0, 0], [0, 0, 0]], score=0.1), candidate([[0, 0, 0], [0, 0, 0]], score=0.95)
    assert assign(tracker, low, high) == (1, None)


def test_reid_leaves_a_near_tie_unassigned(tracker):
    with_colours(tracker, [[0, 0, 0], [0, 0, 0]], [[250, 250, 0], [250, 0, 0]])
    a, b = candidate([[0, 0, 0], [0, 0, 0]], score=0.95), candidate([[0, 0, 0], [0, 0, 0]], score=0.7)
    assert assign(tracker, a, b) == (None, None)


def test_reid_gives_up_on_a_poor_colour_match_for_a_lone_body(tracker):
    # torso 200 and shorts 55 away from slot 0: cost 0.50, above the 0.44 reid cut-off
    with_colours(tracker, [[0, 0, 0], [0, 0, 0]], [[250, 250, 0], [250, 0, 0]])
    assert assign(tracker, candidate([[200, 0, 0], [55, 0, 0]])) == (None, None)
    assert assign(tracker, candidate([[100, 0, 0], [55, 0, 0]])) == (0, None)


def test_reid_with_a_clear_pair_still_refuses_a_distant_colour_match(tracker):
    with_colours(tracker, [[0, 0, 0], [0, 0, 0]], [[0, 255, 255], [250, 250, 250]])
    a = candidate([[250, 250, 0], [50, 0, 0]], score=0.95)  # cost 0.80 for slot 0
    b = candidate([[255, 255, 255], [255, 255, 255]], score=0.9)
    assert assign(tracker, a, b)[0] is None
    assert assign(tracker, a)[0] is None


def test_elimination_never_fills_with_a_second_slots_body(tracker):
    tracker.shape = (160, 320, 3)
    people = [(np.array([40, 20, 32, 120.0]),) * 4]
    assert tracker._by_elimination(people, (None, 0), [[0.1], [0.1]], 0.55, lambda i, j: True) == (None, 0)


def test_elimination_with_two_verified_bodies_is_ambiguous(tracker):
    tracker.shape = (160, 320, 3)
    people = [(np.array([40, 20, 32, 120.0]),) * 4] * 3
    costs = [[0.1, 0.9, 0.1], [0.1, 0.1, 0.9]]
    assert tracker._by_elimination(people, (None, 1), costs, 0.55, lambda i, j: True) == (None, 1)


def test_elimination_needs_exactly_one_empty_slot(tracker):
    tracker.shape = (160, 320, 3)
    people = [(np.array([40, 20, 32, 120.0]),) * 4]
    assert tracker._by_elimination(people, (None, None), [[0.1], [0.1]], 0.55, lambda i, j: True) == (
        None,
        None,
    )


def test_elimination_ignores_bodies_too_small_to_be_a_fighter(tracker):
    tracker.shape = (160, 320, 3)
    people = [(np.array([40, 20, 32, 120.0]),) * 4, (np.array([240, 20, 32, 40.0]),) * 4]
    costs = [[0.9, 0.1], [0.1, 0.9]]
    assert tracker._by_elimination(people, (None, 0), costs, 0.55, lambda i, j: True) == (None, 0)


def test_seed_colours_come_from_the_image_unless_a_detection_sits_on_the_seed(rtmo):
    image = scene([(40, BLUE, 20, 120)])
    image[:, 64:] = RED
    t = PoseTracker(BOXES, "model")
    t._track(Frame(0.0, image), [person(56)])  # a body that only half covers the first seed
    np.testing.assert_array_equal(t.colours[0][0], BLUE)


def test_unsure_torso_joints_fall_back_to_the_box_strips():
    image = np.full((160, 320, 3), RED, np.uint8)
    image[20:140, 40:72] = GREEN
    box, joints, _ = person(200, conf=0.2)  # skeleton far away, over red
    box = np.array([40, 20, 32, 120.0])
    np.testing.assert_array_equal(_appearance(image, box, joints)[0], GREEN)


def test_a_look_alike_sighting_apart_does_not_teach_or_confirm_identity():
    tracker = ContactTracker()
    learn(tracker)
    assert tracker.identity == (0, 1)
    tracker.update(Tracks(1, (LEFT, RIGHT), False), shorts_image(BLUE, BLUE))
    assert tracker.identity is None
