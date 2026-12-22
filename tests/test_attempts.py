import json
import sqlite3
from contextlib import closing
from functools import partial

from scripts import ufc_danger, ufc_feedback
from tests.test_script_writes import make_index
from ufc_analyzer.vision import danger as dg
from ufc_analyzer.vision.dataset import load_index


def test_indexed_attempts(tmp_path, monkeypatch):
    videos = tmp_path / "videos"
    videos.mkdir()
    index = make_index(videos, "a", "b")
    a, b = load_index(index)
    a["live"] = [[10, 310], [400, 500]]
    index.write_text(json.dumps([a, b]))
    monkeypatch.setattr(ufc_feedback, "ROOT", tmp_path)
    monkeypatch.setattr(ufc_danger, "DATA", tmp_path)
    mark = partial(ufc_feedback.mark, "a", "0.mp4", fighter="A", sha256=a["sha256"])
    mark(412, "p")
    mark(412, "1")
    mark(412, "3", fighter="B")
    mark(412, "f")
    mark(413, "u")
    mark(420, "2")
    mark(420, "f")
    mark(425, "1", source="model")
    mark(428, "2", source="play-by-play")
    mark(430, "3", sha256="c" * 64)
    mark(350, "4")
    ufc_feedback.mark("b", "1.mp4", 4, "1", fighter="A", sha256=b["sha256"])
    plays = [{"type": {"text": "Round Start"}, "clock": {"value": 300}}]
    for left in (289, 280, 260):
        plays.append(
            {"type": {"text": "Submission Attempt"}, "clock": {"value": left}, "period": {"number": 2}}
        )
    with closing(sqlite3.connect(tmp_path / "archive.sqlite")) as conn:
        conn.execute("create table fights (id, day, a, b, plays)")
        conn.execute("insert into fights values ('a', '2024-01-01', 'red', 'blue', ?)", (json.dumps(plays),))
        conn.commit()

    events, covered, _ = ufc_danger.build_labels(tmp_path)
    assert dg.attempt_times(events, "a") == [312, 340]
    assert covered == {"a"}
    [attempt] = [
        e for e in events if e["fight"] == "a" and e["source"] == "person" and e["kind"] == "attempt"
    ]
    assert (attempt["attacker"], attempt["sub_type"], attempt["sha256"]) == ("B", "armbar", a["sha256"])
    assert dg.possible_label({"fight": "a"}, [attempt]) is None
    windows = tmp_path / "windows.jsonl"
    windows.write_text(
        "\n".join(json.dumps({"fight": f, "round": 2, "clock": 3, "sha256": a["sha256"]}) for f in ("a", "b"))
    )
    assert ufc_danger.main(["--windows", str(windows)]) == 0
    report = json.loads((tmp_path / "danger/report.json").read_text())
    assert report["attempts_by_source"] == {"person": 1, "pbp": 1, "result": 0}
    assert report["attempts_total"] == 2
    assert report["attempts_withheld_no_review"] == 1
    assert report["windows"]["dropped_no_labels"] == 1
    assert "review" in report["coverage_note"]
    assert report["trained_heads"] == []
    assert report["g3"]["fight"]["missing"] == ["attempts: 2 over 1 fights, need 30 over 4"]


def test_frozen_window_without_contact_answer_is_held_out(tmp_path, monkeypatch):
    monkeypatch.setattr(ufc_danger, "DATA", tmp_path)
    (tmp_path / "videos").mkdir()
    [item] = load_index(make_index(tmp_path / "videos", "a"))
    (tmp_path / "labels").mkdir()
    frozen = {"fight": "a", "sha256": item["sha256"], "t0": 0, "t1": 3, "id": "a:0"}
    (tmp_path / "labels/audit.json").write_text(json.dumps({"windows": [frozen]}))
    rows = [frozen.copy(), frozen | {"id": "a:3", "t0": 3, "t1": 6}]
    ufc_danger.validate_footage(rows)
    assert [r.get("origin") for r in rows] == ["audit", None]
