import json

import pytest

from scripts import ufc_danger, ufc_proof
from tests.test_script_writes import make_index
from ufc_analyzer.vision import danger as dg
from ufc_analyzer.vision.dataset import load_index


def passing_score(horizon):
    metrics = {
        "f1": 0.9,
        "precision": 0.9,
        "recall": 0.9,
        "false_alarms_per_round": 0,
        "median_warning_s": 10,
    }
    return {
        "horizon": horizon,
        "verdict": "pass",
        "fights": 4,
        "model": metrics,
        "constant": metrics,
        "position": metrics,
        "vs": {"constant": {"delta_f1": 0.2, "ci": [0.1, 0.3], "verdict": "pass"}},
    }


@pytest.mark.parametrize("horizon, gate_result", [(20, False), (dg.HORIZON, True)])
def test_danger_cli_only_gates_at_frozen_horizon(tmp_path, monkeypatch, horizon, gate_result):
    class Head:
        def dump(self):
            return {"trained": True}

    monkeypatch.setattr(ufc_danger, "DATA", tmp_path)
    (tmp_path / "videos").mkdir()
    (item,) = load_index(make_index(tmp_path / "videos", "f0"))
    rows = [{"fight": "f0", "t0": 0, "t1": 1, "y": True, "sha256": item["sha256"]}]
    events = [{"fight": "f0", "t0": 0, "t1": 1, "kind": "possible", "source": "person"}]
    protocols = []

    def score(rows, events, athletes, protocol, horizon, draws):
        protocols.append(protocol)
        return passing_score(horizon)

    monkeypatch.setattr(ufc_danger, "build_labels", lambda: (events, set(), {}))
    monkeypatch.setattr(ufc_danger, "load_windows", lambda *args: (rows, 0))
    monkeypatch.setattr(dg, "g3", score)
    monkeypatch.setattr(dg, "position_rows", lambda training, *args: training)
    monkeypatch.setattr(dg, "row_features", lambda row: [1])
    monkeypatch.setattr(dg, "fit_head", lambda x, y: Head())
    monkeypatch.setattr(dg, "MINIMUMS", {"attempts": 1, "fights": 1})

    assert ufc_danger.main(["--out", str(tmp_path), "--horizon", str(horizon)]) == 0
    saved = json.loads((tmp_path / "danger.json").read_text())
    report = json.loads((tmp_path / "report.json").read_text())
    assert (saved["heads"]["attempt"] is not None) == gate_result
    assert ("attempt" in report["trained_heads"]) == gate_result
    assert "possible" in report["trained_heads"]
    result = ufc_proof.g3(report)
    if gate_result:
        assert protocols == ["fight", "fighter"]
        assert result["status"] == "passed"
    else:
        assert protocols == []
        assert "g3" not in report
        assert "not a gate result" in report["g3_status"]
        assert result["status"] == "not yet" and "not a gate result" in result["why"]


def test_attempt_head_rejects_non_frozen_holdout_even_with_default_horizon(monkeypatch):
    monkeypatch.setattr(dg, "fit_head", lambda x, y: pytest.fail("unexpected attempt head training"))
    scores = {"fight": passing_score(dg.HORIZON), "fighter": passing_score(20)}
    assert ufc_danger.fit_gated_heads([], [], scores)["attempt"] is None


@pytest.mark.parametrize("horizon", [20, None])
def test_proof_withholds_legacy_pass_without_frozen_horizon(horizon):
    score = passing_score(horizon)
    if horizon is None:
        del score["horizon"]
    result = ufc_proof.g3({"g3": {"fight": passing_score(dg.HORIZON), "fighter": score}})
    assert result["status"] != "passed"
    assert "not a gate result" in result["why"]


def test_proof_keeps_legacy_pass_with_both_frozen_horizons():
    result = ufc_proof.g3({"g3": {p: passing_score(dg.HORIZON) for p in ("fight", "fighter")}})
    assert result["status"] == "passed"
