"""The proof page shows only what saved reports say."""

import json
from io import BytesIO
from types import SimpleNamespace

import pytest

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


def test_g5_rechecks_saved_pass(tmp_path):
    path = tmp_path / "reproduction.json"
    reports = {"fight_state": {"status": "match"}}
    record = {"verdict": "pass", "reports": reports}
    path.write_text(json.dumps(record))
    assert status(tmp_path, "G5") == "inconclusive"
    reports.update(danger={"status": "match"}, position={"status": "match"})
    path.write_text(json.dumps(record))
    assert status(tmp_path, "G5") == "passed"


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


def test_port_zero_prints_bound_port(monkeypatch, capsys):
    def bind(address, _handler):
        assert address == ("127.0.0.1", 0)
        return SimpleNamespace(server_port=43210, serve_forever=lambda: None)

    monkeypatch.setattr(proof, "Server", bind)
    assert proof.main(["--port", "0"]) == 0
    assert capsys.readouterr().out == "http://127.0.0.1:43210/\n"


def test_agreement_follows_selected_data_directory(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    for data, repeats in ((first, 1), (second, 2)):
        folder = data / "labels"
        folder.mkdir(parents=True)
        rows = []
        for i in range(repeats):
            row = {"key": f"w{i}", "source": "person", "position": "clinch", "control": "A"}
            rows.extend([row | {"id": f"o{i}"}, row | {"id": f"r{i}", "key": f"r:w{i}"}])
        (folder / "contact.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")

    monkeypatch.setenv("UFC_CONTACT_LABELS", str(first / "labels" / "contact.jsonl"))
    monkeypatch.setattr(proof, "DATA", tmp_path)
    for data, repeats in ((first, 1), (second, 2)):
        assert proof.main(["--static", "--data", str(data)]) == 0
        script = (tmp_path / "proof" / "proof.data.js").read_text()
        payload = json.loads(script.removeprefix("window.PROOF=").removesuffix(";\n"))
        assert payload["consistency"]["pairs"] == repeats


def test_g1_shows_measured_containment_and_pilot_counts(tmp_path):
    folder = tmp_path / "models" / "position"
    folder.mkdir(parents=True)
    (folder / "pilot.json").write_text(
        json.dumps({"missing_minimums": ["audit contacts: 23 over 4 fights, need 200 over 5"]})
    )
    g1 = proof.build(tmp_path)["gates"][0]
    cells = json.dumps(g1["blocks"])
    assert g1["status"] == "not yet" and "not gated" in cells and "0.828" in cells and "23 over 4" in cells


def test_missing_holdout_cannot_pass():
    score = SCORE | {
        "g1_contact": dict.fromkeys(SCORE["g1_contact"], True),
        "g2": {"ground": SCORE["g2"]["ground"] | {"verdict": "pass"}},
    }
    report = {"protocols": {"fight": score}, "g1_identity": {"verdict": "pass"}}
    assert proof.g1(report)["status"] == "inconclusive"
    assert proof.g2(report)["status"] == "inconclusive"


def test_g2_requires_every_supported_class_in_both_holdouts():
    result = SCORE["g2"]["ground"] | {"delta_f1": 0.1, "ci": [0.05, 0.2], "verdict": "pass"}
    classes = {"ground": result, "clinch": result}
    report = {
        "supported_classes": list(classes),
        "protocols": {"fight": {"g2": classes}, "fighter": {"g2": classes.copy()}},
    }
    assert proof.g2(report)["status"] == "passed"
    del report["protocols"]["fighter"]["g2"]["clinch"]
    assert proof.g2(report)["status"] == "inconclusive"
    del report["supported_classes"]
    assert proof.g2(report)["status"] == "inconclusive"


def test_withheld_pilot_supersedes_older_scores(tmp_path):
    folder = tmp_path / "models" / "position" / "lr-1"
    folder.mkdir(parents=True)
    (folder / "report.json").write_text(json.dumps({"protocols": {"fight": SCORE, "fighter": SCORE}}))
    (folder.parent / "pilot.json").write_text(json.dumps({"missing_minimums": ["incomplete predictions"]}))
    assert status(tmp_path, "G1") == status(tmp_path, "G2") == "not yet"


@pytest.mark.parametrize(
    ("path", "status"),
    [("/", 200), ("/proof.css", 200), ("/proof.js", 200), ("/proof.data.js", 200), ("/missing", 404)],
)
def test_proof_response_nosniff(tmp_path, path, status):
    request = f"GET {path} HTTP/1.0\r\nHost: 127.0.0.1:8000\r\n\r\n".encode()
    output = BytesIO()
    connection = SimpleNamespace(
        makefile=lambda *_: BytesIO(request), sendall=output.write, settimeout=lambda _: None
    )
    proof.handler(tmp_path)(connection, ("127.0.0.1", 2020), SimpleNamespace(server_port=8000))
    headers = output.getvalue().split(b"\r\n\r\n", 1)[0].split(b"\r\n")
    assert int(headers[0].split()[1]) == status
    assert headers.count(b"X-Content-Type-Options: nosniff") == 1
