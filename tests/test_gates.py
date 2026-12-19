"""Gate arithmetic checked against hand-worked examples."""

import json
from pathlib import Path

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
    truth = ["A", "B", "none", "unclear", "A", "none"]
    pred = ["A", None, "none", "A", "B", "none"]
    position = ["clinch", "clinch", "ground", "clinch", "back", "apart"]  # the apart window never counts
    s = gates.control_scores(truth, pred, position)
    assert s == {"n": 4, "accuracy": pytest.approx(2 / 3), "coverage": 3 / 4}


def test_apart_windows_cannot_inflate_control_or_joint_with_real_label_shares():
    # real audit shares: 19 apart (46%) and 22 contact windows; a model that gets every apart window right
    # and almost no contact window right used to reach joint 20/41 = .49 >= .48 and pass.
    spec = [("f1", "apart", "none")] * 19 + [("f2", "clinch", "A")] * 11 + [("f3", "ground", "B")] * 11
    rows = [{"fight": f, "origin": "audit", "position": p, "control": c} for f, p, c in spec]
    wrong = {"model": ["apart"] * 19 + ["clinch"] * 22, "control": ["none"] * 19 + ["B"] * 11 + ["A"] * 11}
    wrong["model"][19] = "clinch"
    wrong["control"][19] = "A"  # one right contact window
    pred = (
        wrong
        | {k: wrong["model"] for k in ("majority", "geometry", "lr_geometry")}
        | {"index": list(range(41))}
    )
    score = gates.score_protocol(rows, pred, [], draws=20)
    assert score["control"]["n"] == 22 and score["control"]["joint"] == pytest.approx(1 / 22)
    assert score["control"]["accuracy"] == pytest.approx(1 / 22)
    assert gates.g1_contact(score)["joint"] is None
    assert score["control"]["joint"] < gates.THRESHOLDS["joint"]
    assert gates.THRESHOLDS["joint"] > 20 / 41 - 0.02  # the old pass came from apart alone


def test_pilot_clear_control_minimum_counts_audit_windows_only():
    spec = [(f"f{i % 5}", "audit", "ground", "A") for i in range(200)] + [
        ("f0", "proposal", "ground", "A")
    ] * 50
    short, _ = gates.pilot_minimums(rows(spec))
    assert short == []
    short, _ = gates.pilot_minimums(rows(spec[:60] + [("f0", "proposal", "ground", "A")] * 300))
    assert any(s.startswith("clear control labels: 60 ") for s in short)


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
    def check(outcomes):
        exits = [{"fight": str(i // 50), "exit_id": i % 50, "outcome": o} for i, o in enumerate(outcomes)]
        return gates.g1_identity(exits)["verdict"]

    assert check(["ok"] * 50) == "unresolved"
    assert check(["ok"] * 98 + ["swap"] * 2) == "pass"
    assert check(["ok"] * 96 + ["swap"] * 3 + ["lost"]) == "fail"
    assert check(["ok"] * 60 + ["lost"] * 40) == "fail"


def test_g1_contact_thresholds():
    score = {"position_macro_f1": 0.76, "control": {"accuracy": 0.8, "coverage": 0.59, "joint": 0.5}}
    assert gates.g1_contact(score) == {"position_macro_f1": True, "control_accuracy": False, "joint": True}


def test_measured_containment_is_read_from_config_not_gated():
    measured = json.loads(Path(gates.__file__).with_name("containment.json").read_text())
    assert measured["share"] == 0.828 and "containment" not in gates.THRESHOLDS


def test_partial_audit_withholds_both_gates():
    audit = rows([(str(i // 40), "audit", "ground" if i % 2 else "clinch", "A") for i in range(200)])
    missing, supported = gates.pilot_minimums(audit)
    assert not missing
    pred = {name: ["apart"] * 160 for name in gates.BASELINES}
    pred.update(index=list(range(160)), model=[r["position"] for r in audit[:160]], control=["A"] * 160)
    score = gates.score_protocol(audit, pred, supported, draws=10)
    assert all(v is None for v in gates.g1_contact(score).values())
    assert all(score["g2"][p]["verdict"] == "inconclusive" for p in supported)
    assert "160 over 4 fights" in " ".join(score["missing"])


def test_identity_rejects_unknown_and_repeated_exits():
    assert gates.g1_identity(["unknown"] * 100)["verdict"] == "unresolved"
    exit_row = {"fight": "a", "exit_id": 1, "outcome": "ok"}
    assert gates.g1_identity([exit_row] * 100)["verdict"] == "unresolved"
    invalid = [exit_row | {"exit_id": i, "outcome": "unknown"} for i in range(100)]
    assert gates.g1_identity(invalid)["verdict"] == "unresolved"


def test_incomplete_audit_even_above_minimum_or_with_no_predictions():
    audit = rows([(str(i // 40), "audit", "ground", "A") for i in range(240)])
    for n in (200, 0):
        pred = {name: ["apart"] * n for name in gates.BASELINES}
        pred.update(index=list(range(n)), model=["ground"] * n, control=["A"] * n)
        score = gates.score_protocol(audit, pred, ["ground"], draws=10)
        assert score["g2"]["ground"]["verdict"] == "inconclusive"
        assert gates.g1_contact(score)["joint"] is None
