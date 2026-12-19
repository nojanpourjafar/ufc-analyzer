import json

import numpy as np
import pytest

from tests.test_danger import perceive, probs, synthetic
from ufc_analyzer.vision import danger as dg
from ufc_analyzer.vision.types import Perception, Tracks


def test_uninformative_scorer_cannot_win_by_alerting_once_per_round():
    rows, events, _ = synthetic(2)
    times = dg.attempt_times(events, "0")
    rows = [r for r in rows if r["fight"] == "0"]
    always = dg.alert_starts(rows, np.ones(len(rows)), 0.5)
    assert len(always) > 2 * 2  # more than one alert per round: re-armed every horizon
    part = dg.score_fight(rows, np.ones(len(rows)), 0.5, times)
    assert part["alerts"] == len(always) and part["true_alerts"] < part["alerts"]


def test_noise_model_does_not_pass_g3():
    rows, events, athletes = synthetic()
    rng = np.random.default_rng(1)
    for r in rows:  # every feature the model sees is pure noise
        r["position_probs"] = probs(str(rng.choice(["apart", "clinch", "ground"])))
        r["clock"], r["round"] = float(rng.uniform(0, 300)), 1
        r["control_probs"] = tuple(rng.dirichlet([1, 1, 1]))
    out = dg.g3(dg.add_dwell(rows), events, athletes, "fight", draws=100)
    assert out["verdict"] != "pass"


def test_dwell_matches_training_across_rounds():
    seen = []
    orig = dg.features

    def spy(p, c, dwell, rnd, clock):
        seen.append((rnd, clock, dwell))
        return orig(p, c, dwell, rnd, clock)

    head = dg.Logit().fit(np.random.default_rng(0).random((20, len(dg.FEATURES))), [0, 1] * 10)
    # video time runs on through the one-minute break; clock_of gives (round, clock)
    clock_of = lambda t: (1, t) if t < 300 else (2, t - 360)
    stage = dg.DangerStage({"attempt": head, "possible": None, "finish": None}, clock_of)
    dg.features = spy
    try:
        for t in (100.0, 110.0, 120.0, 360.0, 370.0):
            stage.update(
                Tracks(t, None, False),
                Perception(
                    t,
                    "ground",
                    0.9,
                    0,
                    ({}, {}),
                    position_probs=probs("ground"),
                    control_probs=(0.7, 0.2, 0.1),
                ),
            )
    finally:
        dg.features = orig
    rows = [
        {"fight": "f", "round": r, "active": dg.active(r, c), "position_probs": probs("ground")}
        for r, c in ((1, 100.0), (1, 110.0), (1, 120.0), (2, 0.0), (2, 10.0))
    ]
    assert [x[2] for x in seen] == [r["dwell"] for r in dg.add_dwell(rows)] == [0, 10, 20, 0, 10]


def test_non_finite_rows_are_rejected(monkeypatch):
    x = np.random.default_rng(0).random((20, 3))
    x[3, 1] = np.nan
    with pytest.raises(ValueError):
        dg.fit_head(x, [0, 1] * 10)
    rows, events, athletes = synthetic()
    real = dg.position_rows

    def poisoned(*a):
        out = real(*a)
        out[5]["control_probs"] = (float("nan"), 0.2, 0.1)
        return out

    monkeypatch.setattr(dg, "position_rows", poisoned)
    out = dg.g3(rows, events, athletes, "fight", draws=10)
    assert out["verdict"] == "insufficient" and "non-finite" in out["missing"][0]
    head = dg.Logit().fit(np.random.default_rng(0).random((20, len(dg.FEATURES))), [0, 1] * 10)
    stage = dg.DangerStage({"attempt": head, "possible": None, "finish": None}, lambda t: (1, 5.0))
    out = stage.update(Tracks(1.0, None, False), perceive((float("nan"), 0.2, 0.1)))
    assert out.submission_attempt is None


def test_result_event_uses_round_and_length():
    assert dg.result_event("9", 2, 8.2)["t"] == pytest.approx(492.0)
    assert dg.result_event("9", 2, 8.2, 240.0)["t"] == pytest.approx(240 + 192)
    with pytest.raises(ValueError, match="outside round"):
        dg.result_event("9", 1, 8.2)  # round 1 cannot end at minute 8
    with pytest.raises(ValueError, match="outside round"):
        dg.result_event("9", 1, 4.5, 240.0)


def test_outputs_are_written_atomically(tmp_path, monkeypatch):
    from scripts import ufc_danger

    dg.DangerStage({"attempt": None, "possible": None, "finish": None}).save(tmp_path)
    before = (tmp_path / "danger.json").read_text()
    monkeypatch.setattr(dg.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError):
        dg.DangerStage({"attempt": None, "possible": None, "finish": None}, horizon=5.0).save(tmp_path)
    assert (tmp_path / "danger.json").read_text() == before
    assert json.loads(before)["horizon"] == dg.HORIZON
    monkeypatch.undo()
    (tmp_path / "danger.json.tmp").unlink()  # a crash may leave the temp file, never a bad target
    assert ufc_danger.main(["--windows", str(tmp_path / "none.jsonl"), "--out", str(tmp_path)]) == 0
    assert not list(tmp_path.glob("*.tmp"))
