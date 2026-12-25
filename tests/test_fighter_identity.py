"""Naming a fighter from the shorts alone, on synthetic frames."""

import numpy as np

from ufc_analyzer.vision import identity
from ufc_analyzer.vision.contact_features import FIGHTER, SHARED, window_features
from ufc_analyzer.vision.pipeline import _pack, _unpack
from ufc_analyzer.vision.position_model import POSITIONS, Matrix, PositionModel
from ufc_analyzer.vision.types import Body, ContactRegion, Tracks

LOST = (Body("lost", None, None, 0.0),) * 2
RED, GOLD = np.eye(2, 4, dtype=float)


def _joints():
    joints = np.ones((17, 3), dtype=np.float32)
    joints[5:7, :2] = (100, 80), (140, 80)
    joints[11:13, :2] = (105, 180), (135, 180)
    return joints


def _torso(image, box, joints):
    return np.full((2, 3), image.max())


def test_only_solid_bright_large_detections_are_named():
    image = np.full((360, 640, 3), 200, np.uint8)
    good = (np.array([60.0, 40, 130, 280]), _joints(), 0.9)
    small = (np.array([60.0, 40, 40, 100]), _joints(), 0.9)
    unsure = _joints()
    unsure[11, 2] = 0.4
    assert len(identity.signatures(image, [good], _torso)) == 1
    assert identity.signatures(image, [small, (good[0], unsure, 0.9), (*good[:2], 0.4)], _torso) == []
    assert identity.signatures(image // 10, [good], _torso) == []


def test_shown_needs_a_clear_margin():
    refs = [RED, GOLD]
    box = np.array([0.0, 0, 10, 10])
    assert identity.shown([(RED, box)], refs) == (1.0, 0.0)
    assert identity.shown([(GOLD, box)], refs) == (0.0, 1.0)
    assert identity.shown([((RED + GOLD) / 2, box)], refs) == (0.0, 0.0)
    assert identity.shown([(np.zeros(4), box)], refs) == (0.0, 0.0)


def test_references_abstain_on_matching_or_missing_shorts():
    left, right = np.array([0.0, 0, 10, 10]), np.array([50.0, 0, 10, 10])
    pair = [(GOLD, left), (RED, right)]
    refs = identity.references([RED, GOLD], [pair, pair])
    assert np.allclose(refs[0], RED) and np.allclose(refs[1], GOLD)
    assert identity.references([RED, RED], []) is None
    assert identity.references([RED, None], [pair]) is None


def test_shown_survives_the_cache_and_swaps_with_the_fighters():
    def features(found):
        region = ContactRegion((0.0, 0, 100, 100), 0.0, 2, (0, 1), found)
        track = _unpack(_pack(Tracks(1.0, LOST, False, region), 0))
        return window_features([track], 1.0)

    _, a, b, _ = features((0.75, 0.0))
    _, c, d, _ = features((0.0, 0.75))
    column = FIGHTER.index("shorts_shown")
    assert a[column] == 0.75 and b[column] == 0
    assert np.array_equal(a, d) and np.array_equal(b, c)


def test_shorts_allow_control_only_in_a_contact_position():
    m = Matrix(
        np.zeros((3, len(SHARED))), np.zeros((3, len(FIGHTER))), np.zeros((3, len(FIGHTER))), np.ones(3, bool)
    )
    m.shared[:, SHARED.index("contact_frac")] = 1.0
    m.a[:2, FIGHTER.index("shorts_shown")] = 0.5
    model = PositionModel()
    model.threshold = 0.0
    model.control = True
    ground = np.tile(np.array([p == "ground" for p in POSITIONS], float), (3, 1))
    ground[1] = [p == "apart" for p in POSITIONS]
    model.position_probs = lambda _: ground
    model.control_probs = lambda _: np.tile([0.8, 0.1, 0.1], (3, 1))
    assert model.predict(m)[1] == ["A", None, None]
