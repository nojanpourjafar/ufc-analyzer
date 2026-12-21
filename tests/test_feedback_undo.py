"""Undo by id: two tabs saving, then one undoing its own mark, never removes the other's."""

import pytest

from scripts import ufc_feedback as feedback
from scripts import ufc_ringside as screen


@pytest.fixture(autouse=True)
def private(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    monkeypatch.setattr(screen, "LABELS", tmp_path)


def times(fight="f"):
    return [r["t"] for r in feedback.marks(fight, "a.mp4")]


def test_undo_by_id_removes_only_that_mark():
    ten = feedback.mark("f", "a.mp4", 10, "p")
    twenty = feedback.mark("f", "a.mp4", 20, "p")
    assert ten["id"] != twenty["id"]
    assert feedback.mark("f", "a.mp4", 10, "u", target=ten["id"])["id"] == ten["id"]
    assert times() == [20]


def test_undo_refuses_unknown_repeated_and_foreign_ids_without_writing():
    first = feedback.mark("f", "a.mp4", 1, "p")
    other = feedback.mark("g", "a.mp4", 2, "p")
    feedback.mark("f", "a.mp4", 1, "u", target=first["id"])
    snapshot = (tmp := feedback.ROOT / feedback.LEGACY_FEEDBACK).read_bytes()
    for bad in (first["id"], "nope", other["id"]):
        with pytest.raises(ValueError, match="That mark is gone or not yours"):
            feedback.mark("f", "a.mp4", 1, "u", target=bad)
    assert tmp.read_bytes() == snapshot


def test_fighter_edit_reports_and_restores_the_previous_fighter_including_unset():
    row = feedback.mark("f", "a.mp4", 3, "p")
    assert feedback.mark("f", "a.mp4", 3, "a")["prev"] is None
    assert feedback.mark("f", "a.mp4", 3, "b")["prev"] == "A"
    assert feedback.mark("f", "a.mp4", 3, "a", target=row["id"])["fighter"] == "A"
    assert feedback.mark("f", "a.mp4", 3, "n", target=row["id"])["fighter"] is None
    assert feedback.marks("f", "a.mp4")[0]["fighter"] is None
    assert "prev" not in feedback.marks("f", "a.mp4")[0]


def test_market_undo_names_its_mark():
    ten = screen.save_mark("f", {"video": "a.mp4", "t": 10, "label": "moment"})
    twenty = screen.save_mark("f", {"video": "a.mp4", "t": 20, "label": "moment"})
    screen.save_mark("f", {"video": "a.mp4", "t": 10, "label": "undo", "undo": ten["id"]})
    path = feedback.ROOT / "ringside_marks.jsonl"
    before = path.read_bytes()
    for target, fight in ((ten["id"], "f"), ("nope", "f"), (twenty["id"], "g")):
        with pytest.raises(ValueError, match="That mark is gone or not yours"):
            screen.save_mark(fight, {"video": "a.mp4", "t": 1, "label": "undo", "undo": target})
    with pytest.raises(ValueError, match="Invalid mark"):
        screen.save_mark("f", {"video": "a.mp4", "t": 1, "label": "moment", "undo": twenty["id"]})
    assert path.read_bytes() == before
    screen.save_mark("f", {"video": "a.mp4", "t": 20, "label": "undo", "undo": twenty["id"]})


def _legacy_rows():
    import json

    return json.loads((feedback.ROOT / feedback.LEGACY_FEEDBACK).read_text())


def test_editing_an_idless_legacy_row_gives_it_an_id_and_undo_needs_an_id():
    feedback.mark("f", "a.mp4", 1, "p")
    rows = _legacy_rows()
    del rows[0]["id"]
    feedback.save(feedback.ROOT / feedback.LEGACY_FEEDBACK, rows)
    edited = feedback.mark("f", "a.mp4", 1, "a")
    assert edited["id"] and _legacy_rows()[0]["id"] == edited["id"]
    other = feedback.mark("f", "a.mp4", 2, "p")
    before = (feedback.ROOT / feedback.LEGACY_FEEDBACK).read_bytes()
    with pytest.raises(ValueError, match="invalid feedback"):
        feedback.mark("f", "a.mp4", 2, "u")
    assert (feedback.ROOT / feedback.LEGACY_FEEDBACK).read_bytes() == before
    feedback.mark("f", "a.mp4", 2, "u", target=other["id"])


def test_stale_undo_is_refused_and_writes_nothing():
    row = feedback.mark("f", "a.mp4", 1, "p")
    a = feedback.mark("f", "a.mp4", 1, "a", target=row["id"], expect=0)
    b = feedback.mark("f", "a.mp4", 1, "b", target=row["id"], expect=a["rev"])
    path = feedback.ROOT / feedback.LEGACY_FEEDBACK
    before = path.read_bytes()
    with pytest.raises(ValueError, match="That mark was changed since; undo refused"):
        feedback.mark("f", "a.mp4", 1, "n", target=row["id"], expect=a["rev"])  # tab A undoing after B edited
    with pytest.raises(ValueError, match="That mark was changed since; undo refused"):
        feedback.mark("f", "a.mp4", 1, "u", target=row["id"], expect=a["rev"])
    assert path.read_bytes() == before
    assert feedback.mark("f", "a.mp4", 1, "a", target=row["id"], expect=b["rev"])["fighter"] == "A"
