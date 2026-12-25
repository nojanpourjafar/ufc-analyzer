"""Synthetic cached footage and saved heads, never real pilot evidence."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.ufc_windows import audit_hash, load_all
from tests.test_position_model import fixture, matrix, scene
from tests.test_ringside_fight_replay import build
from ufc_analyzer.vision import danger, dataset, exits, pipeline, pose
from ufc_analyzer.vision.position_model import PositionModel


@pytest.fixture
def replay(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = build(tmp_path)
    f.key = "event/fx"
    dataset.INDEX.parent.mkdir(parents=True)
    video = dataset.INDEX.parent / "v.mp4"
    video.write_bytes(b"example")
    item = {
        "path": video.name,
        "fight_id": "fx",
        "date": f.day,
        "source": "local",
        "license": "test",
        "athlete_ids": ["1", "2"],
        "names": f.names,
        "start_offset": 0,
        "live": [[10, 300]],
        "boxes": [[1, 1, 10, 10], [20, 1, 10, 10]],
    }
    dataset.INDEX.write_text(json.dumps([item]))
    pose.DEFAULT_MODEL.parent.mkdir(parents=True)
    pose.DEFAULT_MODEL.write_bytes(b"pose")
    path, key, _ = pipeline._cache(
        dataset.file_hash(video), pose.DEFAULT_MODEL, None, item["boxes"], live=item["live"], boxes_at=13
    )
    rows = [pipeline._pack(scene("ground" if t <= 16 else "apart", 0, t), 0) for t in range(13, 23)]
    rows.extend(pipeline._pack(scene("ground" if t % 2 else "apart", 0, t), 0) for t in range(23, 221))
    pipeline._save_cache(path, key, rows)
    plan = exits.exit_plan(load_all(dataset.INDEX))
    answers = [
        {k: r[k] for k in exits.FIELDS} | {"id": f"{i:032x}", "outcome": "ok"}
        for i, r in enumerate(plan.values())
    ]
    assert len(answers) == 100
    Path("data/labels").mkdir()
    Path("data/labels/exits.json").write_text(json.dumps(answers))
    windows = [{"id": "fx:13", "fight": "fx", "t0": 13, "t1": 16}]
    Path("data/labels/audit.json").write_text(json.dumps({"windows": windows, "repeats": []}))
    return f


def publish():
    labels, tracks = fixture(2, 20)
    model = PositionModel().fit(
        matrix(labels, tracks), [r["position"] for r in labels], [r["control"] for r in labels]
    )
    folder = Path("data/models/position/lr-test")
    model.save(folder, {"training_fights": ["fx"]}, "test")
    score = {
        "g1_contact": dict.fromkeys(("position_macro_f1", "control_accuracy", "joint"), True),
        "g2": {"ground": {"verdict": "pass"}, "apart": {"verdict": "pass"}},
    }
    report = {
        "version": folder.name,
        "protocols": dict.fromkeys(("fight", "fighter"), score),
        "supported_classes": ["ground", "apart"],
        "g1_identity": {"verdict": "pass", "exits": 100, "swaps": 0, "lost": 0},
        "tracker_version": pipeline.TRACKER_VERSION,
        "footage": load_all(dataset.INDEX).shas,
        "audit": audit_hash("data/labels/audit.json"),
    }
    (folder / "report.json").write_text(json.dumps(report))
    d = Path("data/danger")
    head = danger.Logit().fit(np.zeros((2, len(danger.FEATURES))), [0, 1])
    danger.DangerStage({"attempt": head, "possible": head, "finish": None}).save(d)
    g3 = {key: {"horizon": 30, "verdict": "pass"} for key in ("fight", "fighter")}
    (d / "report.json").write_text(
        json.dumps({"g3": g3, "trained_heads": ["attempt", "possible"], "position_version": folder.name})
    )
    return folder, d


def test_replay_reads_current_cached_window_without_moving_prices(replay):
    before = replay.state(1006)
    assert not before["vision"]["position_trained"]
    publish()
    after = replay.state(1006)
    v = after.pop("vision")
    before.pop("vision")
    assert before == after
    assert v["position"] == "ground" and v["top"] == 0
    assert v["position_trained"] and not v["trained"] and not v["actions_trained"]
    assert "seen in training" in v["reasons"]
    assert v["horizon"] == 30 and sum(v["submission_attempt"]) == pytest.approx(0.5)
    assert v["submission_possible"] == v["submission_attempt"] and v["finish"] is None
    assert replay.state(1012)["vision"]["position"] == "standing"
    assert replay.state(1006)["vision"] == v
    assert replay.state(1002)["vision"]["position"] == "unknown"
    json.dumps(v, allow_nan=False)


@pytest.mark.parametrize(
    "issue",
    [
        "position",
        "danger",
        "g3",
        "g1",
        "g2",
        "tracker",
        "video",
        "pilot",
        "retracked",
        "refilmed",
        "refit",
        "audit",
    ],
)
def test_unverified_heads_abstain(replay, issue, monkeypatch):
    folder, d = publish()
    if issue == "tracker":
        monkeypatch.setattr(pipeline, "TRACKER_VERSION", 999)
    elif issue == "video":
        (dataset.INDEX.parent / "v.mp4").write_bytes(b"replacement")
    elif issue == "audit":
        Path("data/labels/audit.json").write_text('{"windows": [], "repeats": []}')
    elif issue == "pilot":
        (folder.parent / "pilot.json").write_text("{}")
    elif issue in ("position", "danger"):
        p = folder / "model.json" if issue == "position" else d / "danger.json"
        blob = json.loads(p.read_text())
        blob["features"].reverse()
        p.write_text(json.dumps(blob))
    else:
        p = (d if issue in ("g3", "refit") else folder) / "report.json"
        report = json.loads(p.read_text())
        if issue == "g3":
            report["g3"]["fighter"]["verdict"] = "insufficient"
        elif issue == "g1":
            report["g1_identity"]["verdict"] = "unresolved"
        elif issue == "retracked":
            report["tracker_version"] -= 1
        elif issue == "refilmed":
            report["footage"]["fx"] = "0" * 64
        elif issue == "refit":
            report["position_version"] = "lr-older"
        else:
            report["protocols"]["fight"]["g2"]["ground"]["verdict"] = "inconclusive"
        p.write_text(json.dumps(report))
    v = replay.state(1006)["vision"]
    assert v["available"] and not v["trained"] and v["submission_attempt"] is None
    assert len(v["reasons"]) > 1
    assert v["position_trained"] == (issue in ("danger", "g3", "refit"))


def test_replay_refuses_stale_exit_evidence_even_after_model_was_loaded(replay):
    publish()
    assert replay.state(1006)["vision"]["position_trained"]
    path = Path("data/labels/exits.json")
    path.write_text("[]")
    v = replay.state(1006)["vision"]
    assert not v["position_trained"] and "identity" in str(v["reasons"])


def test_replay_maps_slot_order_for_display_only(replay):
    publish()
    first = replay.state(1006)["vision"]
    (item,) = json.loads(dataset.INDEX.read_text())
    item["names"].reverse()
    dataset.INDEX.write_text(json.dumps([item]))
    swapped = replay.state(1006)["vision"]
    assert swapped["top"] == 1 and swapped["submission_attempt"] == first["submission_attempt"][::-1]


def test_training_warning_and_control_are_visible():
    from tests.test_mut_js import run_ringside

    run_ringside("""
    current = state({vision:{available:true,position_trained:true,position:"ground",top:0,position_confidence:.87,reasons:["Untrained placeholder","seen in training"]}});
    await get("update()");
    eq(els.position.textContent, "Position · ground · 87.0% · Control: Ann", "control");
    if (!els.notice.textContent.includes("seen in training")) throw Error("missing warning");
    """)


def test_no_prediction_for_an_unscored_class(replay):
    folder, _ = publish()
    path = folder / "report.json"
    report = json.loads(path.read_text())
    report["supported_classes"] = ["apart"]
    for score in report["protocols"].values():
        del score["g2"]["ground"]
    path.write_text(json.dumps(report))
    assert replay.state(1006)["vision"]["position"] == "unknown"


def test_proposals_in_window_export_mark_training_fights(replay):
    folder, _ = publish()
    path = folder / "model.json"
    model = json.loads(path.read_text())
    del model["config"]["training_fights"]
    path.write_text(json.dumps(model))
    windows = Path("data/windows/fx.jsonl")
    windows.parent.mkdir()
    windows.write_text('{"fight":"fx","origin":"proposal","has_data":true}\n')
    assert "seen in training" in replay.state(1006)["vision"]["reasons"]


def test_unreadable_answers_do_not_rehash_the_footage(replay, monkeypatch):
    publish()
    replay.state(1006)
    hashed = []
    real = dataset.file_hash
    monkeypatch.setattr(dataset, "file_hash", lambda p: hashed.append(p) or real(p))
    Path("data/labels/exits.json").write_text("{")
    for _ in range(3):
        assert not replay.state(1006)["vision"]["position_trained"]
    assert hashed == []


def test_unnamed_footage_credits_neither_fighter(replay):
    publish()
    (item,) = json.loads(dataset.INDEX.read_text())
    del item["names"]
    dataset.INDEX.write_text(json.dumps([item]))
    v = replay.state(1006)["vision"]
    assert v["position"] == "ground" and v["top"] is None and v["submission_attempt"] is None
    assert any("no fighter names" in r for r in v["reasons"])
