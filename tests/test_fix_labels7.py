import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import ufc_feedback as feedback
from scripts import ufc_monitor


def test_monitor_side_key_never_adopts_a_concurrent_mark(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    clip = tmp_path / "clip.mp4"
    clip.touch()
    keys = iter("paq")

    def wait_key(_delay):
        key = next(keys)
        if key == "a":  # another session marks between the local mark and the assignment
            feedback.mark("fight", clip.name, 5, "s")
        return ord(key)

    cap = SimpleNamespace(
        get=lambda _: 30,
        isOpened=lambda: True,
        read=lambda: (True, SimpleNamespace(shape=(10, 20))),
        release=lambda: None,
    )
    cv2 = SimpleNamespace(
        CAP_PROP_FPS=0,
        WND_PROP_VISIBLE=0,
        VideoCapture=lambda _: cap,
        imshow=lambda *_: None,
        waitKey=wait_key,
        getWindowProperty=lambda *_: 1,
        destroyAllWindows=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setattr(ufc_monitor, "track", lambda *_: iter([{"boxes": [None, None]}] * 4))
    monkeypatch.setattr(ufc_monitor, "overlay", lambda *_: None)
    ufc_monitor.monitor(str(clip), boxes=[0, 0, 8, 8, 9, 0, 8, 8], fight="fight")
    mine, other = feedback.marks("fight", clip.name)
    assert (mine["fighter"], other["fighter"]) == ("A", None)


def test_fight_missing_from_index_keeps_labels_and_withholds_gate(monkeypatch, tmp_path, capsys):
    from scripts import ufc_train_position as train
    from scripts import ufc_windows
    from tests.test_position_model import fixture

    labels, tracks = fixture(fights=7, per_fight=150)
    for r in labels:
        r["sha256"] = "s" + r["fight"]
    tracks.pop("f6")  # the index no longer lists f6 at all
    tracked = ufc_windows.Tracked(tracks)
    tracked.shas = {f: "s" + f for f in tracks}
    kept, skipped = ufc_windows.current_labels(labels, tracked.shas)
    assert (len(kept), skipped) == (len(labels), 0)

    monkeypatch.setattr(train, "load_all", lambda index: tracked)
    (tmp_path / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in labels))
    (tmp_path / "index.json").write_text(
        json.dumps([{"fight_id": f, "athlete_ids": [f, f + "b"]} for f in tracks])
    )
    code = train.main(["--labels", str(tmp_path / "labels.jsonl"), "--videos", str(tmp_path / "index.json"), "--out", str(tmp_path / "out"), "--draws", "50"])  # fmt: skip
    assert code == 1
    assert not list((tmp_path / "out").glob("lr-*"))
    pilot = json.loads((tmp_path / "out" / "pilot.json").read_text())
    assert pilot["labels"] == len(labels) and pilot["fights_missing_from_index"] == ["f6"]
    assert "f6" in capsys.readouterr().out


def test_incomplete_export_leaves_the_danger_feed_bytes_alone(tmp_path):
    from scripts import ufc_windows as w

    (tmp_path / "v.mp4").write_bytes(b"v")
    index = tmp_path / "index.json"
    item = {"path": "v.mp4", "fight_id": "f", "date": "2025-01-01", "athlete_ids": ["a", "b"], "source": "t",
            "license": "t", "start_offset": 0, "live": [[10, 310]], "boxes": [[0, 0, 1, 1]] * 2}  # fmt: skip
    index.write_text(json.dumps([item]))
    (tmp_path / "m.onnx").write_bytes(b"m")
    feed = tmp_path / "o" / "danger" / "windows.jsonl"
    feed.parent.mkdir(parents=True)
    feed.write_text('{"fight": "f", "t": 1}\n{"fight": "f", "t": 2}\n')
    before = feed.read_bytes()
    args = ["--index", str(index), "--pose", str(tmp_path / "m.onnx"), "--out", str(tmp_path / "o"), "--model", str(tmp_path / "model")]  # fmt: skip
    assert w.main(args + ["--fight", "f"]) == 1  # no cache for f
    assert feed.read_bytes() == before


def test_windows_keep_labels_of_a_fight_the_index_dropped(tmp_path, capsys):
    from scripts import ufc_windows as w

    (tmp_path / "v.mp4").write_bytes(b"v")
    index = tmp_path / "index.json"
    item = {"path": "v.mp4", "fight_id": "f", "date": "2025-01-01", "athlete_ids": ["a", "b"], "source": "t",
            "license": "t", "start_offset": 0, "live": [[10, 310]], "boxes": [[0, 0, 1, 1]] * 2}  # fmt: skip
    index.write_text(json.dumps([item]))
    (tmp_path / "m.onnx").write_bytes(b"m")
    label = {"id": "1", "key": "g:10", "fight": "g", "sha256": "x", "t0": 10, "t1": 13, "origin": "audit",
             "position": "clinch", "control": "none", "source": "person", "blind": False}  # fmt: skip
    labels = tmp_path / "c.jsonl"
    labels.write_text(json.dumps(label) + "\n")
    code = w.main(["--index", str(index), "--labels", str(labels), "--pose", str(tmp_path / "m.onnx"), "--out", str(tmp_path / "o")])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 1 and "missing from the index: g" in out and "skipped" not in out


def test_backtest_report_is_replaced_atomically(tmp_path, monkeypatch):
    import os

    import pandas as pd

    from scripts.ufc_backtest import report_intervals

    path = tmp_path / "reports" / "ufc_backtest.json"
    path.parent.mkdir()
    path.write_text("old\n")
    fights = pd.DataFrame(
        {
            "date": pd.to_datetime(["2010-01-02", "2011-02-03"]),
            "event": ["A", "B"],
            "result": [1, 0],
            "p_model": [0.5, 0.5],
            "p_elo": [0.25, 0.25],
        }
    )

    def boom(*_):
        raise OSError("interrupted")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="interrupted"):
        report_intervals(fights, fights.iloc[:1].assign(p_market=0.75), path)
    assert path.read_text() == "old\n" and list(path.parent.iterdir()) == [path]


def test_label_backup_waits_for_the_writers_lock(tmp_path):
    import fcntl
    import threading
    import time

    from scripts import ufc_train_position as train

    f = tmp_path / "contact.jsonl"
    f.write_text("one\n")
    with open(f, "a+b") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        t = threading.Thread(target=train.backup, args=(f,))
        t.start()
        time.sleep(0.3)
        assert not list(tmp_path.glob("backups/contact-*"))
        held.write(b"two\n")
        held.flush()
        fcntl.flock(held, fcntl.LOCK_UN)
    t.join(5)
    (kept,) = tmp_path.glob("backups/contact-*")
    assert kept.read_text() == "one\ntwo\n"


def test_threshold_tuning_does_not_count_tied_predictions_as_answered(monkeypatch):
    from ufc_analyzer.vision import gates
    from ufc_analyzer.vision.contact_features import FIGHTER, SHARED
    from ufc_analyzer.vision.position_model import Matrix

    class Tied:
        control = True

        def __init__(self, *_):
            pass

        def fit(self, *_):
            return self

        def predict(self, m):
            return ["clinch"] * 5, ["A", "A", None, None, None], [0.9, 0.8, 0.5, 0.5, 0.5]

    monkeypatch.setattr(gates, "PositionModel", Tied)
    n = 5
    m = Matrix(
        np.zeros((n, len(SHARED))), np.zeros((n, len(FIGHTER))), np.zeros((n, len(FIGHTER))), np.ones(n, bool)
    )
    # only 2 of 5 windows get an answer, below the .60 coverage floor: no cut-off may be chosen
    assert gates._inner_threshold(m, ["clinch"] * 5, ["A"] * 5, [([0], [0, 1, 2, 3, 4])], 1.0, 0) == 0.0


ROW = {"id": "1", "key": "f:0", "fight": "f", "origin": "audit", "position": "clinch", "control": "none",
       "source": "person", "blind": False}  # fmt: skip


def test_window_consumers_skip_rows_without_both_times(tmp_path):
    from ufc_analyzer.vision.position_model import read_labels

    path = tmp_path / "c.jsonl"
    path.write_text(
        json.dumps(ROW) + "\n" + json.dumps({**ROW, "id": "2", "key": "f:3", "t0": 3, "t1": 6}) + "\n"
    )
    assert [r["id"] for r in read_labels(path)] == ["1", "2"]  # old readers load exactly as before
    assert [r["id"] for r in read_labels(path, require_window=True)] == ["2"]
    half = {**ROW, "id": "3", "key": "f:6", "t0": 6}
    path.write_text(json.dumps(half) + "\n")
    assert read_labels(path, require_window=True) == []


def test_status_rejects_malformed_nested_audit_rows(tmp_path):
    from scripts import ufc_label_status as st

    labels = tmp_path / "c.jsonl"
    labels.write_text("")
    for bad, error in (
        (
            {"windows": [{}], "repeats": []},
            "expected every window to be an object with a string id and fight",
        ),
        ({"windows": [], "repeats": [1]}, "expected every repeat to be a window id"),
    ):
        audit = tmp_path / "audit.json"
        audit.write_text(json.dumps(bad))
        with pytest.raises(TypeError, match=error):
            st.status(labels, audit)


def test_frozen_audit_from_replaced_footage_is_not_served(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    entries = [{"fight_id": "f", "sha256": "new", "live": [[0, 30]]}]
    frozen = tmp_path / "labels" / "audit.json"
    frozen.parent.mkdir()
    window = {"id": "f:0", "fight": "f", "sha256": "old", "t0": 0, "t1": 3}
    frozen.write_text(json.dumps({"seed": 1, "share": 0.3, "windows": [window], "repeats": []}))
    before = frozen.read_bytes()
    with pytest.raises(ValueError, match="other footage"):
        feedback.contact_plan(entries)
    assert frozen.read_bytes() == before
    frozen.write_text(json.dumps({"windows": [{**window, "sha256": "new"}], "repeats": []}))
    assert feedback.contact_plan(entries)  # matching hashes still serve


def test_proposal_mark_from_other_footage_never_matches_by_time(tmp_path):
    from ufc_analyzer.vision import danger as dg

    mark = {"source": "person", "fight": "1", "position": "ground", "submission": True, "t0": 488, "t1": 491,
            "origin": "proposal", "key": "k", "id": "k", "sha256": "old"}  # fmt: skip
    path = tmp_path / "marks.jsonl"
    path.write_text(json.dumps(mark))
    founder = dg.founder_events(path)
    assert dg.possible_label({"fight": "1", "t0": 488, "t1": 491, "sha256": "new"}, founder) is None
    assert dg.possible_label({"fight": "1", "t0": 488, "t1": 491, "sha256": "old"}, founder) is True
    assert dg.possible_label({"fight": "1", "t0": 488, "t1": 491}, founder) is True  # old windows.jsonl


def test_blind_repeat_waits_40_saved_answers_whatever_the_plan_order(tmp_path, monkeypatch):
    monkeypatch.setenv("UFC_CONTACT_LABELS", str(tmp_path / "contact.jsonl"))

    def w(i, blind=False):
        base = {"id": f"f:{i}", "fight": "f", "sha256": "s", "t0": 3 * i, "t1": 3 * i + 3, "origin": "audit"}
        return base | {"key": "r:" + base["id"] if blind else base["id"], "blind": blind}

    # a regenerated plan that puts the repeat only 3 places after its original
    plan = [w(0), w(1), w(2), w(0, blind=True), *(w(i) for i in range(3, 60))]

    def answer(n):
        shown = feedback.contact_next(plan)["item"]["key"]
        feedback.contact_save(plan, shown, "clinch", "none", request_id=f"{n:032x}")
        return shown

    served = [answer(n) for n in range(45)]
    assert served.index("r:f:0") >= 40
