"""Edge cases for the trained-model paths. Synthetic inputs test the code; they are never evidence about fights."""

import numpy as np
import pytest

from ufc_analyzer.vision import contact_features as cf
from ufc_analyzer.vision import danger as dg
from ufc_analyzer.vision import fight_state as fs
from ufc_analyzer.vision import gates
from ufc_analyzer.vision.position_model import POSITIONS, Matrix, PositionModel
from ufc_analyzer.vision.types import Danger, Frame, Perception

NS, NF = len(cf.SHARED), len(cf.FIGHTER)
CONTACT, IDENT = cf.SHARED.index("contact_frac"), cf.SHARED.index("identity_known_frac")


def matrix(n=60, seed=0, lead=True):
    """Asymmetric data: fighter A's first column is higher when A is on top."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(n, NS))
    shared[:, CONTACT], shared[:, IDENT] = 1.0, 1.0
    a, b = rng.normal(size=(n, NF)), rng.normal(size=(n, NF))
    top = rng.integers(2, size=n)
    a[:, 0] += np.where(top == 0, 3, -3) if lead else 0
    pos = [POSITIONS[1 + int(k)] for k in rng.integers(3, size=n)]
    ctrl = ["AB"[t] for t in top]
    return Matrix(shared, a, b, np.ones(n, bool)), pos, ctrl, top


def test_single_class_training_set_gives_finite_answers_not_a_second_class():
    m, _, ctrl, _ = matrix()
    model = PositionModel().fit(m, ["clinch"] * len(ctrl), ctrl)
    probs = model.position_probs(m)
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1)
    pos, _, _ = model.predict(m)
    assert set(pos) == {"clinch"}


def test_all_unclear_control_trains_no_control_and_survives_save_load(tmp_path):
    m, pos, _, _ = matrix()
    model = PositionModel().fit(m, pos, [None] * len(pos))
    assert model.control is None
    model.save(tmp_path, {}, "h")
    assert PositionModel.load(tmp_path).control is None


@pytest.mark.xfail(
    strict=True, reason="position_model.py:133 untrained control answers 'none' at confidence 1.0"
)
def test_all_unclear_control_abstains_on_every_contact_window():
    m, pos, _, _ = matrix()
    model = PositionModel().fit(m, pos, [None] * len(pos))
    got, ctrl, _ = model.predict(m)
    assert all(c is None for p, c in zip(got, ctrl) if p != "apart")


@pytest.mark.xfail(strict=True, reason="position_model.py:140 NaN probabilities argmax to 'apart'/'none'")
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_features_never_become_a_confident_label(bad):
    m, pos, ctrl, _ = matrix()
    model = PositionModel().fit(m, pos, ctrl)
    shared = m.shared.copy()
    shared[0, 0] = bad
    try:
        got, control, _ = model.predict(Matrix(shared, m.a, m.b, m.has_data))
    except ValueError:
        return
    assert got[0] is None and control[0] is None


@pytest.mark.xfail(strict=True, reason="position_model.py:97 fit has no finite check; NaN poisons the scaler")
def test_non_finite_training_features_are_refused():
    m, pos, ctrl, _ = matrix()
    m.shared[3, 2] = np.nan
    model = PositionModel()
    try:
        model.fit(m, pos, ctrl)
    except ValueError:
        return
    assert np.isfinite(model.position_probs(matrix()[0])).all()


def test_trained_swap_symmetry_on_asymmetric_data():
    m, pos, ctrl, top = matrix()
    model = PositionModel().fit(m, pos, ctrl)
    swapped = Matrix(m.shared, m.b, m.a, m.has_data)
    p, q = model.control_probs(m), model.control_probs(swapped)
    assert np.allclose(p[:, 0], q[:, 1]) and np.allclose(p[:, 2], q[:, 2])
    assert (
        (p[:, 0] > p[:, 1]) == (top == 0)
    ).mean() > 0.8  # it did learn the asymmetry, so the test is not vacuous
    assert np.allclose(model.position_probs(m), model.position_probs(swapped))


def rows_for(fights, per=12, shared_fighter=False):
    rows, athletes = [], {}
    for f in range(fights):
        athletes[f"f{f}"] = ["x", f"b{f}"] if shared_fighter else [f"a{f}", f"b{f}"]
        for k in range(per):
            rows.append(
                {
                    "fight": f"f{f}",
                    "origin": "audit" if k % 2 else "proposal",
                    "position": POSITIONS[k % 3],
                    "control": "A",
                }
            )
    return rows, athletes


def test_no_rows_at_all_scores_nothing_and_withholds_every_verdict():
    empty = Matrix(np.zeros((0, NS)), np.zeros((0, NF)), np.zeros((0, NF)), np.zeros(0, bool))
    pred = gates.cross_predict([], empty, {}, "fight")
    assert pred["index"] == []
    score = gates.score_protocol([], pred, [], draws=5)
    assert score["missing"] and score["n"] == 0
    assert set(gates.g1_contact(score).values()) == {None}


def test_fight_with_zero_labeled_windows_is_withheld():
    rows, athletes = rows_for(3)
    m, *_ = matrix(len(rows))
    keep = [i for i, r in enumerate(rows) if r["fight"] != "f2"]  # f2 has no labeled rows at all
    pred = gates.cross_predict([rows[i] for i in keep], m.take(keep), athletes, "fight")
    score = gates.score_protocol([rows[i] for i in keep], pred, [], draws=5)
    assert score["missing"]
    assert set(gates.g1_contact(score).values()) == {None}


def test_fighter_in_every_fight_leaves_no_training_data_and_withholds():
    rows, athletes = rows_for(6, shared_fighter=True)
    m, *_ = matrix(len(rows))
    pred = gates.cross_predict(rows, m, athletes, "fighter")
    assert pred["index"] == []
    score = gates.score_protocol(rows, pred, ["clinch"], draws=5)
    assert any("incomplete audit predictions" in x for x in score["missing"])
    assert set(gates.g1_contact(score).values()) == {None}
    assert score["g2"]["clinch"]["verdict"] == "inconclusive"


def test_danger_fold_sharing_removes_everything_so_g3_is_insufficient_never_pass():
    from tests.test_danger import synthetic

    rows, events, athletes = synthetic()
    for f in athletes:
        athletes[f] = ["same", f"b{f}"]
    out = dg.g3(rows, events, athletes, "fight", draws=10)
    assert out["verdict"] == "insufficient" and "model" not in out


def test_g3_with_no_rows_is_insufficient():
    out = dg.g3([], [], {}, "fight")
    assert out["verdict"] == "insufficient"


def test_one_fight_bootstrap_has_zero_width_so_nothing_can_pass():
    lo, hi = gates.bootstrap(lambda s: 0.3, ["f"] * 6, draws=20)
    assert lo == hi
    rows = [{"fight": "f", "origin": "audit", "position": "clinch", "control": "A"}] * 40
    pred = {k: ["clinch"] * 40 for k in ("model", "majority", "geometry", "lr_geometry")}
    pred |= {"control": ["A"] * 40, "index": list(range(40))}
    score = gates.score_protocol(rows, pred, ["clinch"], draws=20)
    assert score["missing"] and score["g2"]["clinch"]["verdict"] == "inconclusive"
    assert set(gates.g1_contact(score).values()) == {None}


def test_horizon_boundary_is_open_at_the_start_and_closed_at_thirty_seconds():
    assert dg.attempt_target(100.0, [130.0]) and not dg.attempt_target(100.0, [130.001])
    assert not dg.attempt_target(100.0, [100.0])
    assert dg.finish_target(0.0, 30.0) and not dg.finish_target(0.0, 30.001)
    assert not dg.finish_target(0.0, None)
    rows = [{"round": 1, "active": 10.0}]
    assert dg.score_fight(rows, [1.0], 0.5, [40.0])["warned"] == 1
    assert dg.score_fight(rows, [1.0], 0.5, [40.5])["warned"] == 0


def test_windows_at_first_and_last_second_and_identical_timestamps():
    rows = [
        {"fight": "f", "round": 1, "active": a, "position_probs": {"apart": 1.0}}
        for a in (0.0, 0.0, 300.0, 300.0)
    ]
    assert [r["dwell"] for r in dg.add_dwell(rows)] == [
        0.0,
        0.0,
        300.0,
        300.0,
    ]  # same position throughout; equal stamps add no time
    assert dg.alert_starts([{"round": 1, "active": 0.0}] * 3, [1, 1, 1], 0.5) == [0.0]
    f = dg.features({"apart": 1.0}, (0.5, 0.5, 0.0), 0.0, 5, 300.0)
    assert np.isfinite(f).all() and f[-2:].tolist() == [1.0, 1.0]
    assert dg.split_by_control(0.4, (0.0, 0.0, 1.0)) == (0.2, 0.2)


def test_pbp_attempt_at_clock_zero_and_none_is_not_invented():
    plays = [{"type": {"text": "Submission Attempt"}, "period": {"number": 1}, "clock": {"value": 300.0}}]
    ev, _ = dg.pbp_events("f", plays)
    assert ev[0]["t"] == 0.0
    assert dg.pbp_events("f", [])[0] == []


W = fs.load_weights()
A = np.array([1600, 0.7, 0.2, 0.1, 0.3, 0.1])
B = np.array([1500, 0.6, 0.1, 0.2, 0.2, 0.1])
ROUND = np.array([1, 30, 40, 1, 2, 0, 60.0])
PERC = Perception(0.0, "unknown", 0.0, None, ({}, {}), position_trained=True)
DANGER = Danger(0.0, 30.0, None, None, None)


@pytest.mark.parametrize("shift", [1e9, -1e9])
def test_certain_win_chance_stays_a_probability_in_a_five_round_fight(shift):
    m = fs.StateModel(W, perception_shift=lambda p: shift, use_perception=True)
    m.start(A, B, 5)
    for _ in range(4):
        m.complete_round(ROUND)
    s = m.update(Frame(0.0, np.zeros((1, 1, 3)), 5, 299.0), PERC, DANGER)
    assert s.win[0] in (0.0, 1.0) and sum(s.win) == 1.0 and s.trained
    assert fs._logit(s.win[0]) == pytest.approx(-fs._logit(s.win[1]))


def test_fifth_round_stats_missing_marks_the_state_untrained():
    m = fs.StateModel(W)
    m.start(A, B, 5)
    s = m.update(Frame(0.0, np.zeros((1, 1, 3)), 5, 10.0), PERC, DANGER)
    assert not s.trained and any("missing" in r for r in s.reasons)


def test_identical_clock_twice_keeps_one_history_point_and_no_momentum():
    m = fs.StateModel(W)
    m.start(A, B, 3)
    for _ in range(2):
        s = m.update(Frame(0.0, np.zeros((1, 1, 3)), 1, 0.0), PERC, DANGER)
    assert len(m.history) == 1 and s.momentum is None
