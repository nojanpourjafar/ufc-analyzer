"""Census timing from one-second observations through the real contact tracker."""

from types import SimpleNamespace

import pytest

from scripts.ufc_census import census
from tests.test_contact import FAR, LEFT, LOST, RIGHT, body
from ufc_analyzer.vision.contact import ContactTracker
from ufc_analyzer.vision.types import Tracks

TOUCHING = (body(96, 80), body(117, 80))
APART = (LEFT, RIGHT)
DISTANT = (LEFT, FAR)


@pytest.mark.parametrize(
    ("observations", "raw", "corrected"),
    [
        ([APART] + [(LOST, LOST)] * 3 + [DISTANT], 1, 3),
        ([TOUCHING, DISTANT], 1, 1),
        ([TOUCHING, APART, APART, DISTANT], 3, 1),
        ([TOUCHING] + [APART] * 5, 5, 1),
        ([TOUCHING, APART, TOUCHING, DISTANT], 3, 3),
        ([TOUCHING] + [(LOST, LOST)] * 11, 11, 11),
    ],
)
def test_census_removes_only_apart_samples_held_until_exit(observations, raw, corrected):
    contacts = ContactTracker()
    tracker = SimpleNamespace(contacts=contacts, update_live=lambda frame, live: contacts.update(frame))
    samples = [Tracks(t + 0.75, pair, False) for t, pair in enumerate(observations)]
    result = census({"fight_id": "test", "live": [[0, len(samples)]]}, tracker, samples)
    assert result["exits"] == 1
    assert result["contact_seconds"] == raw
    assert result["contact_seconds_corrected"] == corrected
