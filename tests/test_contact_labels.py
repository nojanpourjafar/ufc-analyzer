import itertools
import json

import pytest

from scripts import ufc_feedback as feedback


@pytest.fixture
def entries(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    return [
        {"fight_id": f, "sha256": f * 64, "live": live}
        for f, live in (("a", [[10, 310], [320, 410]]), ("b", [[5, 125]]))
    ]


def rid(n):
    return f"{n:032x}"


def test_audit_is_frozen_random_stratified_and_non_overlapping(entries):
    audit = feedback.audit_windows(entries)
    live = feedback.grid(entries)
    assert len(live) == 100 + 30 + 40
    assert abs(len(audit["windows"]) - 0.3 * len(live)) <= 10
    for fight in "ab":
        ts = sorted(w["t0"] for w in audit["windows"] if w["fight"] == fight)
        assert all(b - a >= 3 for a, b in itertools.pairwise(ts))
    assert audit["repeats"] and set(audit["repeats"]) <= {w["id"] for w in audit["windows"]}
    # a different footage list must not change the frozen file
    assert feedback.audit_windows(entries[:1]) == audit
    assert json.loads((feedback.ROOT / "labels" / "audit.json").read_text()) == audit


def test_contact_plan_refuses_a_fight_removed_from_the_index(entries):
    feedback.audit_windows(entries)
    frozen = feedback.ROOT / "labels" / "audit.json"
    before = frozen.read_bytes()
    with pytest.raises(ValueError, match="missing from the index: b"):
        feedback.contact_plan(entries[:1])
    assert frozen.read_bytes() == before


def test_reordered_plan_reports_a_deferred_repeat(entries):
    entries = entries[:1]
    entries[0]["live"] = [[0, 150]]
    audit = feedback.audit_windows(entries, share=1)
    assert len(audit["windows"]) == 50 and len(audit["repeats"]) == 5
    scores = dict.fromkeys(audit["repeats"], 1)
    scores[audit["repeats"][-1]] = 0
    plan = feedback.contact_plan(entries, scores)
    answered = []
    while (view := feedback.contact_next(plan))["item"]:
        key = view["item"]["key"]
        if key.startswith("r:"):
            assert len(answered) - answered.index(key[2:]) >= feedback.BLIND_GAP
        answered.append(key)
        feedback.contact_save(plan, key, "ground", "A", request_id=rid(len(answered)))
        if len(answered) == 10:
            scores.update(dict.fromkeys(answered, 0))
            plan = feedback.contact_plan(entries, scores)
    assert (view["done"], view["total"]) == (54, 55)
    assert view["deferred"] == 1


@pytest.mark.parametrize("scores", [None, {}])
def test_plan_hides_origin_and_repeats_come_later(entries, scores):
    plan = feedback.contact_plan(entries, scores)
    audit = feedback.audit_windows(entries)
    blind = [w for w in plan if w["blind"]]
    assert len(blind) == len(audit["repeats"])
    for w in blind:
        original = next(i for i, x in enumerate(plan) if x["key"] == w["id"])
        assert plan.index(w) - original >= 40
    assert set(feedback.contact_next(plan)["item"]) == {"key", "fight", "t0", "t1"}


def test_label_schema_order_undo_and_resume(entries):
    from ufc_analyzer.vision.position_model import read_labels

    plan = feedback.contact_plan(entries)
    first = feedback.contact_next(plan)["item"]
    feedback.contact_save(plan, first["key"], "apart", "A", request_id=rid(1))
    feedback.contact_save(plan, plan[1]["key"], "ground", "B", submission=True, request_id=rid(2))
    feedback.contact_save(plan, plan[1]["key"], "ground", "B", submission=True, request_id=rid(2))
    rows = list(feedback.contact_active().values())
    assert len(rows) == 2
    assert rows[0]["control"] == "none"  # apart forces no control
    assert rows[1] | {} == rows[1] and rows[1]["source"] == "person" and rows[1]["submission"] is True
    assert {"fight", "sha256", "t0", "t1", "origin", "position", "control", "blind"} <= rows[1].keys()
    assert feedback.contact_next(plan)["item"]["key"] == plan[2]["key"]  # reload resumes
    feedback.contact_undo(rid(3))
    assert read_labels(feedback.contact_path()) == rows[:1]
    assert feedback.contact_next(plan)["item"]["key"] == plan[1]["key"]
    for bad in (("zzz", "clinch", "A"), (first["key"], "mount", "A"), (first["key"], "clinch", "C")):
        with pytest.raises(ValueError, match="invalid contact label"):
            feedback.contact_save(plan, *bad, request_id=rid(9))


def test_torn_last_line_is_skipped_and_marks_survive(entries):
    plan = feedback.contact_plan(entries)
    feedback.contact_save(plan, plan[0]["key"], "clinch", "unclear", request_id=rid(1))
    with (feedback.ROOT / "labels" / "contact.jsonl").open("ab") as f:
        f.write(b'{"id": "torn')
    feedback.contact_save(plan, plan[1]["key"], "scramble", "none", request_id=rid(2))
    assert [r["position"] for r in feedback.contact_active().values()] == ["clinch", "scramble"]


def test_submission_details_are_optional_validated_and_dropped_without_submission(entries):
    plan = feedback.contact_plan(entries)
    save = feedback.contact_save
    save(
        plan,
        plan[0]["key"],
        "ground",
        "A",
        submission=True,
        attacker="B",
        sub_type="choke",
        request_id=rid(1),
    )
    save(plan, plan[1]["key"], "ground", "A", submission=True, request_id=rid(2))
    save(plan, plan[2]["key"], "ground", "A", attacker="A", sub_type="leg lock", request_id=rid(3))
    rows = list(feedback.contact_active().values())
    assert [(r["attacker"], r["sub_type"]) for r in rows] == [("B", "choke"), (None, None), (None, None)]
    for bad in ({"attacker": "C"}, {"sub_type": "kick"}):
        with pytest.raises(ValueError, match="invalid contact label"):
            save(plan, plan[3]["key"], "ground", "A", submission=True, request_id=rid(9), **bad)
    assert feedback.contact_next(plan)["pace"] == {"today": 3, "hour": 3}


def test_proposals_come_from_pose_cache_never_audit_and_stay_under_a_quarter(entries, monkeypatch):
    import numpy as np

    from ufc_analyzer.vision import pipeline
    from ufc_analyzer.vision.pose import DEFAULT_MODEL

    monkeypatch.chdir(feedback.ROOT)
    DEFAULT_MODEL.parent.mkdir(parents=True)
    DEFAULT_MODEL.write_bytes(b"test model")
    item = entries[0]
    item["boxes"] = [[0, 0, 10, 10], [50, 0, 10, 10]]
    path, key, _ = pipeline._cache(
        item["sha256"], DEFAULT_MODEL, None, item["boxes"], live=item["live"], boxes_at=13
    )
    rows = np.zeros(4, pipeline.POSE_ROW)
    rows["t"] = [100, 106, 112, 118]
    rows["boxes"] = [[[0, 0, 10, 10], [50, 0, 10, 10]]] * 2 + [[[0, 0, 10, 10], [5, 0, 10, 10]]] * 2
    rows["confidence"] = [[1, 1], [1, 1], [1, 1], [1, 0]]
    pipeline._save_cache(path, key, rows)
    assert feedback.pose_contact_starts(entries) == [("a", 112.0)]
    audit = {w["id"] for w in feedback.audit_windows(entries)["windows"]}
    plan = feedback.contact_plan(entries)
    proposals = [w for w in plan if w["origin"] == "proposal"]
    assert proposals and not {w["id"] for w in proposals} & audit
    assert len(proposals) <= len(plan) / 3


def test_undo_takes_back_the_latest_event_and_restores_an_earlier_label(entries):
    plan = feedback.contact_plan(entries)
    feedback.contact_save(plan, plan[0]["key"], "clinch", "A", request_id=rid(1))
    feedback.contact_save(plan, plan[1]["key"], "ground", "B", request_id=rid(2))
    feedback.contact_save(plan, plan[0]["key"], "back", "B", request_id=rid(3))  # relabel the first window
    feedback.contact_undo(rid(4))
    assert feedback.contact_active()[plan[0]["key"]]["position"] == "clinch"  # restored, not dropped
    assert plan[1]["key"] in feedback.contact_active()
    feedback.contact_undo(rid(5))  # now the ground label, not whichever key came last in a dict
    assert list(feedback.contact_active()) == [plan[0]["key"]]


def test_reused_request_id_with_other_content_is_rejected_not_dropped(entries):
    plan = feedback.contact_plan(entries)
    feedback.contact_save(plan, plan[0]["key"], "clinch", "A", request_id=rid(1))
    feedback.contact_save(plan, plan[0]["key"], "clinch", "A", request_id=rid(1))  # a true retry is fine
    with pytest.raises(ValueError, match="request ID already used for a different label"):
        feedback.contact_save(plan, plan[1]["key"], "ground", "B", request_id=rid(1))


def test_score_order_keeps_the_audit_set_spreads_fights_and_reports_progress(entries, monkeypatch):
    from ufc_analyzer.vision import gates

    plain = feedback.contact_plan(entries)
    audit = {w["id"] for w in feedback.audit_windows(entries)["windows"]}
    # High-scoring repeat originals already leave room for their blind follow-ups.
    repeats = feedback.audit_windows(entries)["repeats"]
    scores = {w["id"]: 1 if w["id"] in repeats else (hash(w["id"]) % 97) / 97 for w in plain}
    plan = feedback.contact_plan(entries, scores)
    assert (
        {w["id"] for w in plan if w["origin"] == "audit"}
        == audit
        == {w["id"] for w in plain if w["origin"] == "audit"}
    )
    assert sorted(w["key"] for w in plan) == sorted(w["key"] for w in plain)
    firsts = [w for w in plan if w["origin"] == "audit" and not w["blind"]]
    assert {w["fight"] for w in firsts[:2]} == {"a", "b"}  # fights take turns
    a = [w["id"] for w in firsts if w["fight"] == "a"]
    assert [scores[i] for i in a] == sorted((scores[i] for i in a), reverse=True)

    monkeypatch.setenv("UFC_CONTACT_LABELS", str(feedback.ROOT / "scratch.jsonl"))
    for n, w in enumerate(firsts[:6]):
        feedback.contact_save(plan, w["key"], "apart" if n == 0 else "ground", "A", request_id=rid(n + 20))
    got = feedback.contact_next(plan)
    want = gates.pilot_progress(
        [
            {**w, "origin": "audit", "position": "apart" if n == 0 else "ground", "control": "A"}
            for n, w in enumerate(firsts[:6])
        ]
    )
    assert got["progress"]["contacts"] == want["contacts"] == 5
    assert got["progress"]["clear"] == want["clear"] and got["progress"]["audit_contacts"] == 200
    assert (
        got["upcoming"]["key"]
        == plan[plan.index(next(w for w in plan if w["key"] == got["item"]["key"])) + 1]["key"]
    )
    assert not (feedback.ROOT / "labels" / "contact.jsonl").exists()


@pytest.mark.parametrize("flag", ["submission", "false_alarm"])
def test_contact_requires_boolean_flags(entries, flag):
    plan = feedback.contact_plan(entries)
    with pytest.raises(ValueError, match="submission and false_alarm must be booleans"):
        feedback.contact_save(plan, plan[0]["key"], "ground", "A", request_id=rid(1), **{flag: "false"})


def test_undo_reads_under_exclusive_lock(entries, monkeypatch):
    import fcntl

    plan = feedback.contact_plan(entries)
    feedback.contact_save(plan, plan[0]["key"], "ground", "A", request_id=rid(1))
    loads = json.loads

    def load_under_lock(line):
        with (
            feedback.contact_path().open("rb") as other,
            pytest.raises(BlockingIOError, match="Resource temporarily unavailable$"),
        ):
            fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return loads(line)

    with monkeypatch.context() as patch:
        patch.setattr(json, "loads", load_under_lock)
        feedback.contact_undo(rid(2))
        feedback.contact_undo(rid(2))
    assert not feedback.contact_live()
    assert len(feedback.contact_events()) == 2


def test_undo_id_expires_after_another_save(entries):
    plan = feedback.contact_plan(entries)
    key = plan[0]["key"]
    feedback.contact_save(plan, key, "ground", "A", request_id=rid(1))
    feedback.contact_undo(rid(2))
    feedback.contact_save(plan, key, "ground", "B", request_id=rid(3))
    with pytest.raises(ValueError, match="request ID"):
        feedback.contact_undo(rid(2))
    assert feedback.contact_active()[key]["id"] == rid(3)
    feedback.contact_undo(rid(4))
    assert not feedback.contact_live()


def test_contact_append_skips_invalid_events(entries):
    plan = feedback.contact_plan(entries)
    path = feedback.contact_path()
    path.write_text("null\n")
    feedback.contact_save(plan, plan[0]["key"], "ground", "A", request_id=rid(1))
    assert [r["id"] for r in feedback.contact_live()] == [rid(1)]
    assert feedback.contact_next(plan)["done"] == 1


def test_undo_rejects_a_save_request_id(entries):
    plan = feedback.contact_plan(entries)
    feedback.contact_save(plan, plan[0]["key"], "ground", "A", request_id=rid(1))
    with pytest.raises(ValueError, match="request ID"):
        feedback.contact_undo(rid(1))


def test_legacy_feedback_locks_snapshot(tmp_path, monkeypatch):
    import fcntl

    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    read = feedback.read

    def read_under_lock(name, default):
        with (
            (tmp_path / "feedback.json.lock").open("a+b") as other,
            pytest.raises(BlockingIOError, match="Resource temporarily unavailable$"),
        ):
            fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return read(name, default)

    monkeypatch.setattr(feedback, "read", read_under_lock)
    feedback.mark("f", "clip.mp4", 1, "p")
    feedback.mark("f", "clip.mp4", 2, "p")
    assert [r["t"] for r in read("feedback.json", [])] == [1, 2]


def test_short_plan_defers_blind_repeats(entries):
    entries[0]["live"] = [[0, 90]]
    audit = feedback.audit_windows(entries[:1])
    assert audit["repeats"]
    assert not any(w["blind"] for w in feedback.contact_plan(entries[:1]))


@pytest.mark.parametrize("missing", ["origin", "fight", "control", "t0", "t1"])
def test_incomplete_contact_does_not_hide_next_label(entries, caplog, missing):
    plan = feedback.contact_plan(entries)
    feedback.contact_save(plan, plan[1]["key"], "ground", "B", request_id=rid(2))
    path = feedback.contact_path()
    good = path.read_text()
    bad = {**json.loads(good), "id": rid(1), "key": plan[0]["key"]}
    del bad[missing]
    path.write_text(json.dumps(bad) + "\n" + good)
    result = feedback.contact_next(plan)
    assert result["done"] == result["progress"]["contacts"] == 1
    assert result["item"]["key"] == plan[0]["key"]
    assert "Skipping corrupt contact label at line 1" in caplog.text


def test_single_log_snapshot_per_contact_response(entries, monkeypatch):
    plan = feedback.contact_plan(entries)
    feedback.contact_save(plan, plan[0]["key"], "ground", "A", request_id=rid(1))
    loads = json.loads
    reads = []

    def count_reads(line):
        reads.append(line)
        return loads(line)

    monkeypatch.setattr(json, "loads", count_reads)
    assert feedback.contact_next(plan)["progress"]["contacts"] == 1
    assert len(reads) == 1


def test_undo_work_scales_with_events():
    from ufc_analyzer.vision import labels

    class Counted(dict):
        reads = 0

        def __getitem__(self, key):
            Counted.reads += 1
            return super().__getitem__(key)

    events = [Counted(id=str(i)) for i in range(1000)]
    events.extend({"undo": str(i)} for i in range(0, 1000, 10))
    assert labels.survivors(events) == [events[i] for i in range(1000) if i % 10]
    assert Counted.reads <= 2 * len(events)


def test_repeats_at_end_keep_their_original_order_at_minimum_gap(entries):
    entries[0]["live"] = [[0, 390]]
    plan = feedback.contact_plan(entries[:1])
    assert sum(not w["blind"] for w in plan) == 40
    assert [w["id"] for w in plan[40:]] == [w["id"] for w in plan[:4]]


def test_contact_skips_bare_person_rows_and_invalid_timestamps(entries, caplog):
    plan = feedback.contact_plan(entries)
    feedback.contact_save(plan, plan[0]["key"], "ground", "A", request_id=rid(1))
    path = feedback.contact_path()
    bare = {"id": rid(2), "key": "bare", "position": "apart", "source": "person"}
    bad_time = {**json.loads(path.read_text()), "id": rid(3), "key": "bad", "received": None}
    with path.open("a") as stream:
        for row in (bare, bad_time):
            stream.write(json.dumps(row) + "\n")
    assert feedback.contact_next(plan)["done"] == 1
    assert caplog.text.count("Skipping corrupt contact label") == 2
