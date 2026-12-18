"""Gate arithmetic checked against hand-worked examples."""

import numpy as np
import pytest

from ufc_analyzer.vision import gates


def test_f1_worked_example():
    truth = ["a", "a", "a", "b", "b", "c"]
    pred = ["a", "a", "b", "b", "b", "a"]
    assert gates.f1(truth, pred, "a") == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))  # tp2 fp1 fn1 = 4/6
    assert gates.f1(truth, pred, "b") == pytest.approx(4 / 5)  # tp2 fp1 fn0
    assert gates.f1(truth, pred, "c") == 0.0
    assert gates.macro_f1(truth, pred) == pytest.approx((2 / 3 + 4 / 5 + 0) / 3)


def test_control_scores_keep_unclear_separate_from_none_and_count_abstentions():
    truth = ["A", "B", "none", "unclear", "A"]
    pred = ["A", None, "none", "A", "B"]
    s = gates.control_scores(truth, pred)
    assert s == {"n": 4, "accuracy": pytest.approx(2 / 3), "coverage": 3 / 4}


def test_threshold_keeps_coverage_and_picks_best_accuracy():
    conf = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    right = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    # coverage >= .6 needs tau <= .4 (6 of 10 kept); of those, tau .4 keeps 5 right of 6 and is the only choice
    assert gates.tune_threshold(conf, right) == pytest.approx(0.4)
    assert gates.tune_threshold([], []) == 0.0


def rows(spec):
    return [{"fight": f, "origin": o, "position": p, "control": c} for f, o, p, c in spec]


def test_pilot_minimums_name_what_is_missing():
    short, supported = gates.pilot_minimums(rows([("f1", "audit", "clinch", "none")] * 3))
    assert len(short) == 2 and "audit contacts: 3 over 1 fights" in short[0] and supported == []
    many = [(f"f{i % 6}", "audit", "ground", "A") for i in range(240)]
    short, supported = gates.pilot_minimums(rows(many))
    assert short == [] and supported == ["ground"]


def test_fighters_in_several_fights_are_held_out_together():
    athletes = {"1": ["oliveira", "x"], "2": ["oliveira", "y"], "3": ["z", "oliveira"], "4": ["p", "q"]}
    sets = gates.holdout_sets(athletes)
    assert sets["1"] == {"1", "2", "3"} and sets["4"] == {"4"}


def test_bootstrap_resamples_whole_fights():
    fights = ["a"] * 5 + ["b"] * 5
    values = np.array([1.0] * 5 + [0.0] * 5)
    lo, hi = gates.bootstrap(lambda s: values[s].mean(), fights, draws=400, seed=1)
    assert lo == 0.0 and hi == 1.0  # with two fights the mean can only be 0, .5 or 1


def test_identity_gate():
    assert gates.g1_identity(["ok"] * 50)["verdict"] == "unresolved"
    assert gates.g1_identity(["ok"] * 98 + ["swap"] * 2)["verdict"] == "pass"
    assert gates.g1_identity(["ok"] * 96 + ["swap"] * 3 + ["lost"])["verdict"] == "fail"
    assert gates.g1_identity(["ok"] * 60 + ["lost"] * 40)["verdict"] == "fail"


def test_g1_contact_thresholds():
    score = {"position_macro_f1": 0.76, "control": {"accuracy": 0.8, "coverage": 0.59, "joint": 0.5}}
    assert gates.g1_contact(score) == {
        "position_macro_f1": True,
        "control_accuracy": False,
        "joint": True,
        "containment": None,
    }
    assert gates.g1_contact(score, 0.89)["containment"] is False
