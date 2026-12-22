import json

import numpy as np
import pytest

from tests.test_danger import g3_sample, perceive, probs, synthetic
from ufc_analyzer.data import fight_minutes
from ufc_analyzer.vision import danger as dg
from ufc_analyzer.vision.types import Perception, Tracks


@pytest.mark.parametrize(
    ("order", "sha256", "expected"),
    [
        (("positive", "stale"), "current", True),
        (("stale", "positive"), "current", True),
        (("positive", "stale", "undo_stale"), "current", True),
        (("positive", "stale", "undo_positive"), "current", None),
        (("positive", "stale", "clear"), "current", False),
        (("positive", "stale", "clear", "undo_clear"), "current", True),
        (("positive", "stale"), None, False),
        (("clear", "stale", "positive"), None, True),
        (("positive", "legacy_clear"), "current", False),
        (("positive", "invalid_hash"), "current", True),
    ],
)
def test_possible_label_selects_latest_matching_footage(tmp_path, order, sha256, expected):
    path = tmp_path / "contact.jsonl"
    interval = {"fight": "1", "t0": 488, "t1": 491}
    mark = interval | {"source": "person", "origin": "proposal", "key": "same", "position": "ground"}
    answers = {
        "positive": mark | {"sha256": "current", "submission": True},
        "clear": mark | {"sha256": "current", "submission": False},
        "stale": mark | {"sha256": "stale", "submission": False},
        "legacy_clear": mark | {"submission": False},
        "invalid_hash": mark | {"sha256": ["current"], "submission": False},
        "undo_clear": {"undo": "clear"},
        "undo_positive": {"undo": "positive"},
        "undo_stale": {"undo": "stale"},
    }
    path.write_text("\n".join(json.dumps(answers[name] | {"id": name}) for name in order))
    row = interval | ({"sha256": sha256} if sha256 else {})
    assert dg.possible_label(row, dg.founder_events(path)) is expected


def test_uninformative_scorer_cannot_win_by_alerting_once_per_round():
    rows, events, _ = synthetic(2)
    times = dg.attempt_times(events, "0")
    rows = [r for r in rows if r["fight"] == "0"]
    always = dg.alert_starts(rows, np.ones(len(rows)), 0.5)
    assert len(always) > 2 * 2  # more than one alert per round: re-armed every horizon
    part = dg.score_fight(rows, np.ones(len(rows)), 0.5, times)
    assert part["alerts"] == len(always) and part["true_alerts"] < part["alerts"]


def test_noise_model_does_not_pass_g3():
    rows, events, athletes = g3_sample()
    rng = np.random.default_rng(1)
    for r in rows:  # every feature the model sees is pure noise
        r["position_probs"] = probs(str(rng.choice(["apart", "clinch", "ground"])))
        r["clock"], r["round"] = float(rng.uniform(0, 300)), 1
        r["control_probs"] = tuple(rng.dirichlet([1, 1, 1]))
    out = dg.g3(dg.add_dwell(rows), events, athletes, "fight", draws=100)
    assert out["fights"] == 16 and out["model"]["attempts"] == 32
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
    with pytest.raises(ValueError, match="non-finite training row"):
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
    minutes = fight_minutes(2, "3:12", "3 Rnd (4-4-4)")
    assert dg.result_event("9", 2, minutes, 240.0)["t"] == pytest.approx(240 + 192)
    with pytest.raises(ValueError, match="outside round"):
        dg.result_event("9", 2, 8.2, 240.0)
    with pytest.raises(ValueError, match="outside round"):
        dg.result_event("9", 1, 8.2)  # round 1 cannot end at minute 8
    with pytest.raises(ValueError, match="outside round"):
        dg.result_event("9", 1, 4.5, 240.0)


def test_outputs_are_written_atomically(tmp_path, monkeypatch):
    from scripts import ufc_danger

    dg.DangerStage({"attempt": None, "possible": None, "finish": None}).save(tmp_path)
    before = (tmp_path / "danger.json").read_text()
    monkeypatch.setattr(dg.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError, match="crash"):
        dg.DangerStage({"attempt": None, "possible": None, "finish": None}, horizon=5.0).save(tmp_path)
    assert (tmp_path / "danger.json").read_text() == before
    assert json.loads(before)["horizon"] == dg.HORIZON
    monkeypatch.undo()
    assert list(tmp_path.iterdir()) == [tmp_path / "danger.json"]
    assert ufc_danger.main(["--windows", str(tmp_path / "none.jsonl"), "--out", str(tmp_path)]) == 0
    assert not list(tmp_path.glob("*.tmp"))


def test_alerts_and_attempts_match_one_to_one():
    rows = [{"active": t, "round": 1} for t in range(0, 27, 3)]
    repeated = dg.score_fight(rows, [1, 0] * 4 + [1], 0.5, [30])
    assert repeated["alerts"] == 5
    assert repeated["true_alerts"] == repeated["warned"] == 1
    assert dg.pool([repeated])["f1"] == pytest.approx(1 / 3)
    constant = dg.score_fight(rows, np.ones(len(rows)), 0.5, [27, 30])
    assert constant["true_alerts"] == constant["warned"] == 1
    paired = dg.score_fight(rows[:3], [1, 0, 1], 0.5, [0, 30, 36])
    assert paired["warning"] == [30, 30]


def test_duplicate_pbp_attempts_cannot_credit_two_alerts():
    events = [
        {"fight": "synthetic", "axis": "active", "source": "pbp", "kind": "attempt", "t": t}
        for t in (133, 133, 135, 170, 170, 204, 245)
    ]
    times = dg.attempt_times(events, "synthetic")
    rows = [{"active": t, "round": 1} for t in (103, 105, 108)]
    score = dg.score_fight(rows, [1, 0, 1], 0.5, times)
    assert score["alerts"] == 2
    assert score["true_alerts"] == score["warned"] == 1
    assert score["warning"] == [30]
    assert times == [133, 170, 204, 245]


def test_invalid_inputs_do_not_change_live_dwell():
    head = dg.Logit().fit(np.random.default_rng(0).random((20, len(dg.FEATURES))), [0, 1] * 10)
    clocks = iter([(1, np.nan), (1, 1), (2, 2), (1, 3)])
    stage = dg.DangerStage({"attempt": head, "possible": None, "finish": None}, lambda t: next(clocks))
    tracks = Tracks(1.0, None, False)
    valid = perceive((0.7, 0.2, 0.1))
    assert stage.update(tracks, valid).submission_attempt is None
    assert stage.update(tracks, valid).submission_attempt is not None
    assert stage.update(tracks, perceive((0.7, 0.2, np.nan))).submission_attempt is None
    assert stage.update(tracks, valid).submission_attempt is not None
    assert stage.dwell.since == 1


def test_empty_rerun_replaces_trained_model_and_failure_keeps_run(tmp_path, monkeypatch):
    from scripts import ufc_danger

    head = dg.Logit().fit(np.random.default_rng(0).random((20, len(dg.FEATURES))), [0, 1] * 10)
    dg.DangerStage({"attempt": head, "possible": None, "finish": None}).save(tmp_path)
    (tmp_path / "labels.jsonl").write_text('{"old": true}\n')
    (tmp_path / "report.json").write_text('{"trained_heads": ["attempt"]}')
    files = [tmp_path / name for name in ("labels.jsonl", "danger.json", "report.json")]
    before = [path.read_bytes() for path in files]
    windows = tmp_path / "windows.jsonl"
    windows.write_text("{")
    args = ["--out", str(tmp_path), "--windows", str(windows)]
    with pytest.raises(json.JSONDecodeError, match="Expecting property name enclosed in double quotes"):
        ufc_danger.main(args)
    assert [path.read_bytes() for path in files] == before
    windows.write_text("")
    assert ufc_danger.main(args) == 0
    assert not dg.DangerStage.load(tmp_path).trained
    assert json.loads(files[2].read_text())["trained_heads"] == []
    assert windows.read_text() == ""

    before = [path.read_bytes() for path in files]
    replace = dg.os.replace

    def fail_switch(src, dst):
        if dst.parent == tmp_path:
            raise OSError("interrupted publication")
        replace(src, dst)

    monkeypatch.setattr(dg.os, "replace", fail_switch)
    with pytest.raises(OSError, match="interrupted"):
        ufc_danger.main([*args, "--horizon", "10"])
    assert [path.read_bytes() for path in files] == before


def test_publication_keeps_current_and_previous_generations(tmp_path):
    from scripts import ufc_danger

    current = tmp_path / ".danger-current"
    (tmp_path / "report.json").write_text("legacy")
    stage = dg.DangerStage()
    previous = None
    for report in ("first", "second", "third"):
        ufc_danger.publish(tmp_path, [], stage, report)
        latest = tmp_path / current.readlink()
        assert (tmp_path / "report.json").read_text() == report
        generations = {p for p in tmp_path.glob(".danger-*") if p.is_dir() and not p.is_symlink()}
        if previous is None:
            (previous,) = generations - {latest}
            assert (previous / "report.json").read_text() == "legacy"
        assert generations == {latest, previous}
        previous = latest


@pytest.mark.parametrize(
    "case", ["replaced", "missing", "stale_feed", "unhashed", "missing_video", "current"]
)
def test_g3_checks_frozen_audit_and_feed_before_training(tmp_path, monkeypatch, case):
    from scripts import ufc_danger
    from tests.test_script_writes import make_index
    from ufc_analyzer.vision import dataset

    rows, events, athletes = g3_sample()
    monkeypatch.setattr(ufc_danger, "DATA", tmp_path)
    monkeypatch.setattr(
        ufc_danger, "build_labels", lambda: (events, set(athletes), dict.fromkeys(athletes, 300))
    )
    videos = tmp_path / "videos"
    videos.mkdir()
    index = make_index(videos, *athletes)
    items = dataset.load_index(index)
    for item in items:
        item["athlete_ids"] = athletes[item["fight_id"]]
    index.write_text(json.dumps(items))
    shas = {item["fight_id"]: item["sha256"] for item in items}
    frozen = {"fight": "0", "sha256": shas["0"], "id": "0:0", "t0": 0, "t1": 3}
    if case == "missing":
        frozen["fight"] = "absent"
    elif case == "replaced":
        frozen["sha256"] = "old"
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels/audit.json").write_text(json.dumps({"windows": [frozen]}))
    for row in rows:
        row["sha256"] = shas[row["fight"]]
    if case == "stale_feed":
        (videos / "1.mp4").write_bytes(b"replacement")
    elif case == "unhashed":
        del rows[0]["sha256"]
    elif case == "missing_video":
        (videos / "0.mp4").unlink()
    (tmp_path / "danger").mkdir()
    (tmp_path / "danger/windows.jsonl").write_text("\n".join(map(json.dumps, rows)))

    assert ufc_danger.main(["--draws", "50"]) == 0
    report = json.loads((tmp_path / "danger/report.json").read_text())
    if case == "current":
        assert [report["g3"][p]["verdict"] for p in ("fight", "fighter")] == ["pass", "pass"]
        assert report["trained_heads"] == ["attempt"]
    else:
        assert "g3" not in report and report["trained_heads"] == []
        assert report["windows"]["used"] == 0 and "withheld" in report["status"]
        assert not dg.DangerStage.load(tmp_path / "danger").trained
