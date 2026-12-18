"""Fight-state stage: swap symmetry, momentum, reasons, video gating, no odds. Fixtures are synthetic."""

import re
from pathlib import Path

import numpy as np
import pytest

from ufc_analyzer.inplay import score
from ufc_analyzer.vision import fight_state as fs
from ufc_analyzer.vision.types import Danger, Frame, Perception

W = fs.load_weights()
A = np.array([1600, 0.7, 0.2, 0.1, 0.3, 0.1])
B = np.array([1500, 0.6, 0.1, 0.2, 0.2, 0.1])
R1 = np.array([1, 30, 40, 1, 2, 0, 60.0])
R2 = np.array([0, -20, -15, 0, -1, 1, -40.0])
PERC = Perception(0.0, "unknown", 0.0, None, ({}, {}))
DANGER = Danger(0.0, 60.0, None, None, None)


def frame(rnd, clock):
    return Frame(0.0, np.zeros((1, 1, 3)), rnd, clock)


def state(model, rnd, clock, perception=PERC):
    return model.update(frame(rnd, clock), perception, DANGER)


def fight(a, b, rounds, total=3):
    m = fs.StateModel(W)
    m.start(a, b, total)
    for r in rounds:
        m.complete_round(r)
    return m


def test_matches_round_model_and_sums_to_one():
    m = fight(A, B, [R1, R2])
    s = state(m, 3, 0.0)
    x, c = fs.inputs(A, B, [R1, R2], 3)
    assert s.win[0] == pytest.approx(score(W, x, c)["a"], abs=1e-12)
    assert sum(s.win) == pytest.approx(1, abs=1e-12)
    assert s.trained
    assert sum(m.method.values()) == pytest.approx(1, abs=1e-9)
    assert sum(m.round_finish.values()) == pytest.approx(1 - m.method["a_decision"] - m.method["b_decision"])


@pytest.mark.parametrize("rounds", [[], [R1], [R1, R2]])
def test_swap_symmetry(rounds):
    s = state(fight(A, B, rounds), len(rounds) + 1, 0.0)
    t = state(fight(B, A, [-r for r in rounds]), len(rounds) + 1, 0.0)
    assert s.win[0] == pytest.approx(t.win[1], abs=1e-12)
    assert s.win[1] == pytest.approx(t.win[0], abs=1e-12)


def test_momentum_is_win_change_over_60_active_seconds():
    m = fight(A, B, [])
    assert state(m, 1, 0.0).momentum is None
    assert state(m, 1, 59.0).momentum is None  # fewer than 60 s exist
    assert state(m, 1, 60.0).momentum == pytest.approx(0.0)  # win unchanged within a round


def test_momentum_value_across_a_break():
    m = fight(A, B, [])
    state(m, 1, 240.0)  # win0 pre-round
    p0 = state(m, 1, 299.0).win[0]
    m.complete_round(R1)
    s = state(m, 2, 0.0)  # active 300; reference sample at 240 s is p0
    assert s.momentum == pytest.approx(s.win[0] - p0)


def test_reasons_map_to_real_input_changes():
    m = fight(A, B, [R1, R2])
    s = state(m, 3, 0.0)
    prior = fs.forecast(W, A, B, [], 3)[0]["a"]
    after1 = fs.forecast(W, A, B, [R1], 3)[0]["a"]
    after2 = fs.forecast(W, A, B, [R1, R2], 3)[0]["a"]
    assert s.reasons[0] == f"pre-fight history: fighter 0 at {prior:.0%}"
    pairs = [(prior, after1), (after1, after2)]
    round_reasons = [r for r in s.reasons if r.startswith("round ")]
    assert len(round_reasons) == 2
    for n, (reason, (b4, af)) in enumerate(zip(round_reasons, pairs), 1):
        verb, pp = re.fullmatch(rf"round {n} (won|lost) on the round model: ([+-]\d+) pp", reason).groups()
        assert verb == ("won" if af > b4 else "lost")
        assert int(pp) == round(100 * (af - b4))


def test_missing_round_stats_is_untrained_and_says_so():
    s = state(fight(A, B, [R1]), 3, 10.0)  # round 2 stats never supplied
    assert not s.trained and any("missing" in r for r in s.reasons)


def test_unloaded_history_is_placeholder():
    s = state(fs.StateModel(W), 1, 0.0)
    assert s.win == (0.5, 0.5) and not s.trained and s.momentum is None


def test_video_ignored_unless_trained_and_enabled():
    shift = lambda p: 1.0
    base = state(fight(A, B, [R1]), 2, 0.0).win
    trained = Perception(0.0, "ground", 0.9, 0, ({}, {}), position_trained=True)
    for flag, perc in ((False, trained), (True, PERC)):  # flag off, or perception untrained
        m = fight(A, B, [R1])
        m.shift, m.use_perception = shift, flag
        assert state(m, 2, 0.0, perc).win == base
    m = fight(A, B, [R1])
    m.shift, m.use_perception = shift, True
    s = state(m, 2, 0.0, trained)
    assert s.win[0] > base[0] and s.reasons[-1].startswith("video: +")


def test_no_odds_anywhere():
    root = Path(__file__).resolve().parent.parent
    for f in ("ufc_analyzer/vision/fight_state.py", "scripts/ufc_fight_state.py"):
        assert not re.search(r"odds|kalshi|market|price", (root / f).read_text(), re.IGNORECASE), f
    import inspect

    assert not [p for p in inspect.signature(fs.StateModel.start).parameters if re.search("odds|price", p)]
