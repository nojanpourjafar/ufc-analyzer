"""Synthetic pose detections exercise contact without video or a model."""

import numpy as np
import pytest

from ufc_analyzer.vision import pipeline
from ufc_analyzer.vision.contact import ContactTracker
from ufc_analyzer.vision.types import Body, ContactRegion, Tracks

SIZE = (320, 160)
LOST = Body("lost", None, None, 0.0)
BLUE, RED = (230, 10, 10), (10, 10, 230)


def body(x, width=36):
    joints = np.tile([x + width / 2, 60, 0.95], (17, 1))
    joints[[5, 6, 11, 12], 0] = [x + width * f for f in (0.3, 0.7, 0.3, 0.7)]
    joints[[5, 6, 11, 12], 1] = [45, 45, 82, 82]
    return Body("tracked", (x, 20, width, 120), joints, 0.95)


LEFT, RIGHT = body(40), body(118)  # 0.65 body heights apart: clearly apart, still one exchange
FAR = body(240)  # 1.67 heights from LEFT


def image(*colors):
    frame = np.zeros((*SIZE[::-1], 3), dtype=np.uint8)
    for person, color in zip((LEFT, RIGHT), colors, strict=True):
        x, y, w, h = person.box
        frame[y : y + h, x : x + w] = color
    return frame


def assert_contact(result, members):
    assert result.bodies == (LOST, LOST)
    assert result.contact.members == members
    return result.contact


def test_overlap_enters_and_requires_five_apart_frames():
    tracker = ContactTracker()
    overlap = (body(96, 80), body(117, 80))
    result = tracker.update(Tracks(0, overlap, False), size=SIZE)
    assert assert_contact(result, 2).box == pytest.approx((75.8, 8, 141.4, 144))
    assert result.contact.since == 0
    assert_contact(tracker.update(Tracks(1, (LEFT, RIGHT), False), size=SIZE), 2)
    assert_contact(tracker.update(Tracks(2, (LOST, LOST), False), size=SIZE), 0)
    for t in range(3, 7):
        result = tracker.update(Tracks(t, (LEFT, RIGHT), False), size=SIZE)
        assert_contact(result, 2)
    result = tracker.update(Tracks(7, (LEFT, RIGHT), False), size=SIZE)
    assert result.contact is None


def test_fighters_far_apart_end_the_region_at_once_but_only_when_both_are_tracked():
    overlap = (body(96, 80), body(117, 80))
    tracker = ContactTracker()
    assert_contact(tracker.update(Tracks(0, overlap, False), size=SIZE), 2)
    assert tracker.update(Tracks(1, (LEFT, FAR), False), size=SIZE).contact is None
    # A far candidate (an official, a spectator) beside one tracked fighter is not a separation.
    tracker = ContactTracker()
    assert_contact(tracker.update(Tracks(0, overlap, False), size=SIZE), 2)
    assert_contact(tracker.update(Tracks(1, (LEFT, LOST), False), size=SIZE, candidates=[FAR]), 2)
    # A weak far detection (a referee or spectator taken as the second fighter) does not end it either.
    weak = Body("tracked", FAR.box, FAR.joints, 0.69)
    tracker = ContactTracker()
    assert_contact(tracker.update(Tracks(0, overlap, False), size=SIZE), 2)
    assert_contact(tracker.update(Tracks(1, (LEFT, weak), False), size=SIZE), 2)
    # Repeated, it neither widens the region nor ends it after five samples.
    region = assert_contact(tracker.update(Tracks(2, (LEFT, weak), False), size=SIZE), 2).box
    for t in range(3, 9):
        assert assert_contact(tracker.update(Tracks(t, (LEFT, weak), False), size=SIZE), 2).box == region


def test_weak_detections_enter_at_once_only_in_a_fresh_shot():
    for members, (bodies, count) in enumerate([((LOST, LOST), 0), ((body(142), LOST), 1)]):
        fresh = ContactTracker()
        region = assert_contact(fresh.update(Tracks(1, bodies, False), size=SIZE), count)
        assert region.since == 1 and region.identity is None
        x, y, w, h = region.box
        assert 0 <= x < x + w <= SIZE[0] and 0 <= y < y + h <= SIZE[1]
        # After a pair was seen, weak frames still need three in a row.
        seen = ContactTracker()
        seen.update(Tracks(0, (LEFT, RIGHT), False), size=SIZE)
        for t in (1, 2):
            assert seen.update(Tracks(t, bodies, False), size=SIZE).contact is None
        assert assert_contact(seen.update(Tracks(3, bodies, False), size=SIZE), count).since == 1


def test_cut_starts_a_new_region_and_never_carries_the_old_one():
    tracker = ContactTracker()
    overlap = (body(96, 80), body(117, 80))
    assert_contact(tracker.update(Tracks(0, overlap, False), size=SIZE), 2)
    result = tracker.update(Tracks(1, (LOST, LOST), True), size=SIZE)
    assert result.cut and result.contact.since == 1 and tracker.identity is None
    # Two fighters seen apart right after a cut are not contact.
    tracker = ContactTracker()
    assert_contact(tracker.update(Tracks(0, overlap, False), size=SIZE), 2)
    result = tracker.update(Tracks(1, (LEFT, RIGHT), True), size=SIZE)
    assert result.cut and result.contact is None


def test_region_is_padded_inside_the_frame():
    tracker = ContactTracker()
    result = tracker.update(Tracks(0, (body(0, 80), body(20, 80)), False), size=SIZE)
    x, y, w, h = result.contact.box
    assert (x, y) == (0, 8) and x + w <= SIZE[0] and y + h <= SIZE[1]
    assert w == pytest.approx(100 + 0.2 * 100) and h == pytest.approx(144)


def test_empty_detections_expire_the_carried_region():
    tracker = ContactTracker()
    overlap = (body(96, 80), body(117, 80))
    assert_contact(tracker.update(Tracks(0, overlap, False), size=SIZE), 2)
    assert_contact(tracker.update(Tracks(5, (LOST, LOST), False), size=SIZE), 0)
    assert tracker.update(Tracks(15.5, (LOST, LOST), False), size=SIZE).contact is None
    assert tracker.update(Tracks(60, (LOST, LOST), False), size=SIZE).contact is None
    # A detection afterwards starts from nothing rather than from the old box.
    assert tracker.box is None


@pytest.mark.parametrize(
    ("seed", "exit_colors", "expected"),
    [
        ((LEFT, RIGHT), (RED, BLUE), (1, 0)),
        ((RIGHT, LEFT), (RED, BLUE), (0, 1)),
        ((LEFT, RIGHT), (BLUE, BLUE), None),
    ],
)
def test_exit_identity_is_symmetric_and_abstains_on_ties(seed, exit_colors, expected):
    pytest.importorskip("cv2", reason="shorts colour histograms need OpenCV (pip install -e '.[vision]')")
    tracker = ContactTracker()
    tracker.update(Tracks(0, seed, False), image(BLUE, RED))
    overlap = (body(96, 80), body(117, 80))
    assert_contact(tracker.update(Tracks(1, overlap, False), size=SIZE), 2)
    for t in range(2, 7):
        result = tracker.update(Tracks(t, (LEFT, RIGHT), False), image(*exit_colors))
    assert result.contact is None and tracker.identity == expected
    boxes = tuple(person.box for person in result.bodies)
    apart_boxes = (LEFT.box, RIGHT.box)
    assert boxes == ((None, None) if expected is None else tuple(apart_boxes[i] for i in expected))


def test_contact_round_trips_when_a_pose_cache_is_replaced(tmp_path):
    regions = [
        None,
        ContactRegion((0, 12, 80, 60), 0.125, 2, (1, 0)),
        ContactRegion((0, 12, 80, 60), 0.125, 0, None),
    ]
    tracks = [Tracks(float(i), (LOST, LOST), i == 0, region) for i, region in enumerate(regions)]
    rows = [pipeline._pack(track, i) for i, track in enumerate(tracks)]
    path = tmp_path / "pose" / "contact.npz"
    pipeline._save_cache(path, "first", rows[:1])
    pipeline._save_cache(path, "replacement", rows)
    with np.load(path, allow_pickle=False) as cache:
        assert cache["key"].item() == "replacement"
        assert cache["rows"]["dropped"].tolist() == [0, 1, 2]
        assert [pipeline._unpack(row) for row in cache["rows"]] == tracks
    assert list(path.parent.iterdir()) == [path]


def test_census_counts_only_observed_exits():
    from types import SimpleNamespace

    from scripts.ufc_census import census

    region = ContactRegion((0, 0, 100, 100), 0, 0, None)
    observations = iter(
        [
            Tracks(1.75, (LOST, LOST), False, region),
            Tracks(2.75, (LOST, LOST), True),
            Tracks(3.75, (LOST, LOST), False, region),
            Tracks(4.75, (LEFT, RIGHT), False),
            Tracks(5.75, (LOST, LOST), False, region),
            None,
            Tracks(9.75, (LEFT, RIGHT), False),
        ]
    )
    tracker = SimpleNamespace(
        contacts=ContactTracker(),
        update=lambda frame: None,
        update_live=lambda frame, live: next(observations),
    )
    item = {"fight_id": "test", "live": [[0, 7], [9, 10]], "boxes_at": 1}
    samples = [SimpleNamespace(t=t) for t in [1, 1.75, 2.75, 3.75, 4.75, 5.75, 6.75, 9.75]]
    assert census(item, tracker, samples) == {
        "sample_seconds": 1,
        "fight_id": "test",
        "contact_seconds": 3,
        "contact_seconds_corrected": 3,
        "apart_seconds": 3,
        "unobserved_seconds": 2,
        "exchanges": 3,
        "exits": 1,
        "cut_ends": 1,
    }
