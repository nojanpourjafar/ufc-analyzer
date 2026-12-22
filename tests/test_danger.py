"""Code checks on synthetic fixtures. They test the code and are never evidence about fights."""

import json
import re

import numpy as np

from scripts import ufc_danger
from ufc_analyzer.vision import danger as dg
from ufc_analyzer.vision.position_model import POSITIONS
from ufc_analyzer.vision.types import Perception, Tracks


def probs(top):
    return {p: (0.8 if p == top else 0.05) for p in POSITIONS}


def synthetic(n_fights=16, seed=0):
    """Fights where attempts follow ground time; also returns events and athletes."""
    rng = np.random.default_rng(seed)
    rows, events, athletes = [], [], {}
    for f in range(n_fights):
        fight = str(f)
        athletes[fight] = [f"a{f}", f"b{f}"]
        for rnd in (1, 2):
            for clock in range(0, 300, 3):
                ground = 100 <= clock < 160
                top = "ground" if ground else str(rng.choice(["apart", "clinch"]))
                rows.append(
                    {
                        "fight": fight,
                        "t": clock + 300 * rnd,
                        "round": rnd,
                        "clock": float(clock),
                        "active": dg.active(rnd, float(clock)),
                        "position_probs": probs(top),
                        "origin": "proposal",
                        "has_data": True,
                        "position": top,
                        "control": "A",
                        "shared": [float(ground), float(top == "apart")],
                        "a": [1],
                        "b": [0],
                        "control_probs": (0.7, 0.2, 0.1),
                    }
                )
            events.append(
                {
                    "fight": fight,
                    "kind": "attempt",
                    "t": dg.active(rnd, 150.0),
                    "attacker": None,
                    "source": "pbp",
                    "axis": "active",
                }
            )
    rows.sort(key=lambda r: (r["fight"], r["active"]))
    return dg.add_dwell(rows), events, athletes


def g3_sample():
    # Two horizons before each attempt and one after, sampled inside the 10s alert gap.
    rows, events, athletes = synthetic()
    sample = [r for r in rows if 90 <= r["clock"] <= 180 and r["clock"] % 6 == 0]
    return dg.add_dwell(sample), events, athletes


def perceive(ctrl):
    return Perception(1.0, "ground", 0.9, 0, ({}, {}), position_probs=probs("ground"), control_probs=ctrl)


def test_g3_beats_baselines_on_synthetic():
    rows, events, athletes = g3_sample()
    out = dg.g3(rows, events, athletes, "fight", draws=100)
    assert out["verdict"] == "pass"
    assert out["model"]["recall"] > 0.9 and out["model"]["median_warning_s"] > 0
    assert out["model"]["f1"] > out["constant"]["f1"]


def test_refuses_below_minimum_samples():
    rows, events, athletes = synthetic(n_fights=2)
    out = dg.g3(rows, events, athletes, "fight")
    assert out["verdict"] == "insufficient" and "model" not in out


def test_untrained_returns_none():
    stage = dg.DangerStage(clock_of=lambda t: (1, 0.0))
    d = stage.update(Tracks(1.0, None, False), perceive((0.7, 0.2, 0.1)))
    assert (d.submission_possible, d.submission_attempt, d.finish) == (None, None, None)


def test_swap_symmetric():
    rows, events, _ = synthetic()
    x = np.array([dg.row_features(r) for r in rows])
    y = [dg.attempt_target(r["active"], dg.attempt_times(events, r["fight"])) for r in rows]
    heads = {"attempt": dg.fit_head(x, y), "possible": None, "finish": None}

    def ask(ctrl):
        stage = dg.DangerStage(heads, lambda t: (1, 130.0))
        return stage.update(Tracks(1.0, None, False), perceive(ctrl)).submission_attempt

    a, b = ask((0.7, 0.2, 0.1)), ask((0.2, 0.7, 0.1))
    assert a is not None and np.allclose(a, b[::-1]) and a[0] > a[1]


def test_features_leak_nothing():
    allowed = "p_({})|control_mass|control_gap|log_dwell|clock|round".format("|".join(POSITIONS))
    assert all(re.fullmatch(allowed, n) for n in dg.FEATURES)
    rows, _, _ = synthetic(1)
    noisy = [r | {"odds": 1.5, "name": "x", "elo": 9, "fighter_names": ["a", "b"]} for r in rows]
    assert np.array_equal([dg.row_features(r) for r in rows], [dg.row_features(r) for r in noisy])


def test_pbp_and_result_events():
    plays = [
        {"type": {"text": "Round Start"}, "period": {"number": 1}, "clock": {"value": 300.0}},
        {"type": {"text": "Submission Attempt"}, "period": {"number": 2}, "clock": {"value": 116.0}},
    ]
    ev, length = dg.pbp_events("9", plays)
    assert length == 300.0 and ev[0]["t"] == 300 + 184 and ev[0]["source"] == "pbp"
    ev.append(dg.result_event("9", 2, 8.2))  # finish 8 s after the attempt: merged, not double counted
    assert len(dg.attempt_times(ev, "9")) == 1


def test_script_dry_run(tmp_path, capsys):
    assert ufc_danger.main(["--windows", str(tmp_path / "none.jsonl"), "--out", str(tmp_path)]) == 0
    assert "no windows" in capsys.readouterr().out


def test_heads_are_saved_only_past_their_gate():
    rows, events, _athletes = synthetic()
    for r in rows:
        r["y"] = dg.attempt_target(r["active"], dg.attempt_times(events, r["fight"]))
    founder = [{"fight": "0", "kind": "possible", "t0": 0, "t1": 1000}]  # one fight, far below the minimum
    heads = ufc_danger.fit_gated_heads(rows, founder, {"fight": {"verdict": "not shown"}})
    assert heads == {"attempt": None, "possible": None, "finish": None}
    assert ufc_danger.fit_gated_heads(rows, founder, {"fight": {"verdict": "pass"}})["attempt"] is None
    passed = {p: {"verdict": "pass"} for p in ("fight", "fighter")}
    assert ufc_danger.fit_gated_heads(rows, founder, passed)["attempt"] is not None
    assert (
        ufc_danger.fit_gated_heads([r | {"origin": "audit"} for r in rows], founder, passed)["attempt"]
        is None
    )


def uneven(counts=(27, 1, 1, 1)):
    rows, events, athletes = [], [], {}
    for f, n in enumerate(counts):
        fight = str(f)
        athletes[fight] = [fight, f"b{fight}"]
        for rnd in range(1, n + 1):
            for clock in (3, 9, 15, 21, 27, 60):
                rows.append(
                    {
                        "fight": fight,
                        "round": rnd,
                        "clock": clock,
                        "active": dg.active(rnd, clock),
                        "t": dg.active(rnd, clock),
                        "position_probs": probs("ground"),
                        "control_probs": (0.7, 0.2, 0.1),
                        "shared": [clock],
                        "a": [1],
                        "b": [0],
                        "has_data": True,
                        "origin": "proposal",
                        "position": "ground" if clock == 60 else "clinch",
                        "control": "A",
                    }
                )
            events.append({"fight": fight, "axis": "active", "kind": "attempt", "t": dg.active(rnd, 70)})
    return dg.add_dwell(rows), events, athletes


def test_untrainable_outer_fold_withholds_g3():
    rows, events, athletes = uneven()
    out = dg.g3(rows, events, athletes, draws=10)
    assert out["verdict"] == "insufficient", out.get("model")
    assert out["missing"] == ["0: untrainable attempt fold"]


def test_outer_holdout_cannot_supply_position_labels_for_training_fights():
    rows, events, athletes = uneven((8, 8, 7, 7))
    athletes["1"][1] = "b0"
    for r in rows:
        if r["fight"] == "3":
            r["position"] = "ground"
    # For outer fight 0 and training fight 2, excluding both sets of fighters leaves only fight 3.
    out = dg.g3(rows, events, athletes, draws=10)
    assert out["verdict"] == "insufficient"
    assert "position" in " ".join(out["missing"])


def test_audit_marks_are_never_training_events(tmp_path):
    path = tmp_path / "marks.jsonl"
    mark = {"source": "person", "fight": "1", "position": "ground", "submission": True, "t0": 488, "t1": 491}
    path.write_text(
        "\n".join(json.dumps(mark | {"origin": o, "key": o, "id": o}) for o in ("proposal", "audit"))
    )
    assert len(dg.founder_events(path)) == 1


def test_build_labels_skips_timeless_proposals_and_keeps_legacy_marks(tmp_path):
    path = tmp_path / "labels" / "contact.jsonl"
    path.parent.mkdir()
    proposal = {"source": "person", "fight": "1", "position": "ground", "origin": "proposal"}
    rows = [
        proposal | {"id": "1", "key": "status", "control": "A"},
        proposal | {"id": "2", "key": "legacy", "submission": True, "t0": 0, "t1": 3},
        proposal | {"id": "3", "key": "contact", "control": "B", "t0": 3, "t1": 6},
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    events, _, _ = ufc_danger.build_labels(tmp_path)
    assert [(e["kind"], e["t0"], e["t1"]) for e in events] == [("possible", 0, 3), ("clear", 3, 6)]


def test_possible_joins_exact_window():
    founder = [{"fight": "1", "kind": "possible", "t0": 488, "t1": 491}]
    row = {"fight": "1", "t": 491, "t0": 488, "t1": 491}
    assert dg.possible_label(row, founder) is True
    for change in ({"fight": "2"}, {"t0": 485, "t1": 488, "t": 488}, {"t0": 487}, {"t1": 492, "t": 492}):
        assert dg.possible_label(row | change, founder) is None


def test_g3_rejects_cached_only_windows_and_uncovered_attempts():
    rows, events, athletes = uneven((8, 8, 7, 7))
    out = dg.g3(rows, events + [events[0] | {"t": 1}], athletes, draws=10)
    assert out["verdict"] == "insufficient" and "prediction window" in out["missing"][0]
    for r in rows:
        del r["has_data"], r["shared"], r["a"], r["b"]
    assert dg.g3(rows, events, athletes, draws=10)["verdict"] == "insufficient"
