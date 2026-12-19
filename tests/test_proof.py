"""The proof page shows only what saved reports say."""

import json

from scripts import ufc_proof as proof

SCORE = {
    "n": 210,
    "position_macro_f1": 0.5,
    "position_macro_f1_ci": [0.4, 0.6],
    "joint_ci": [0.1, 0.2],
    "control": {"n": 120, "accuracy": 0.7, "coverage": 0.7, "joint": 0.3},
    "per_fight": {"f1": {"n": 40, "position_macro_f1": 0.5, "control": {"accuracy": 0.7, "joint": 0.3}}},
    "g2": {
        "ground": {
            "best_baseline": "majority",
            "delta_f1": 0.01,
            "ci": [-0.1, 0.1],
            "verdict": "inconclusive",
        }
    },
    "g1_contact": {
        "position_macro_f1": False,
        "control_accuracy": False,
        "joint": False,
    },
}


def status(data, gate):
    return {g["id"]: g for g in proof.build(data)["gates"]}[gate]["status"]


def test_missing_reports_are_not_run(tmp_path):
    built = proof.build(tmp_path)
    assert built["market"] is None
    assert {g["status"] for g in built["gates"]} == {"not yet"}


def test_failed_gate_renders_failed_with_report_numbers(tmp_path):
    folder = tmp_path / "models" / "position" / "lr-1"
    folder.mkdir(parents=True)
    (folder / "report.json").write_text(
        json.dumps(
            {"usable": 210, "protocols": {"fight": SCORE, "fighter": SCORE}, "g1_identity": "unresolved"}
        )
    )
    assert status(tmp_path, "G1") == "failed"
    assert status(tmp_path, "G2") == "inconclusive"
    cells = json.dumps(proof.build(tmp_path)["gates"][0]["blocks"])
    assert "0.5" in cells and "0.7" in cells


def test_numbers_follow_the_json(tmp_path):
    scenarios = {
        "KXUFCFIGHT": {
            "15": {
                "model": {"n": 9, "brier": 0.31},
                "market": {"brier": 0.12},
                "net": -1.5,
                "trades": [{"cost": 2.0}, {"cost": 3.0}],
                "net_ci": [-2, 0],
                "relative": {"brier": 0.19, "brier_ci": [0.1, 0.2]},
            }
        }
    }
    (tmp_path / "scenarios.json").write_text(json.dumps(scenarios))
    m = proof.build(tmp_path)["market"]
    assert (m["model_brier"], m["market_brier"], m["debit"], m["net"]) == (0.31, 0.12, 5.0, -1.5)


def test_static_copy_goes_to_target_only(tmp_path):
    out = proof.write_static(tmp_path / "proof", tmp_path)
    assert sorted(p.name for p in out.iterdir()) == ["proof.css", "proof.data.js", "proof.html", "proof.js"]


def test_g1_shows_measured_containment_and_pilot_counts(tmp_path):
    folder = tmp_path / "models" / "position"
    folder.mkdir(parents=True)
    (folder / "pilot.json").write_text(
        json.dumps({"missing_minimums": ["audit contacts: 23 over 4 fights, need 200 over 5"]})
    )
    g1 = proof.build(tmp_path)["gates"][0]
    cells = json.dumps(g1["blocks"])
    assert g1["status"] == "not yet" and "not gated" in cells and "0.828" in cells and "23 over 4" in cells
