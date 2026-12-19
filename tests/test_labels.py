import json

import pytest

from ufc_analyzer.vision import labels
from ufc_analyzer.vision.agreement import read_rows
from ufc_analyzer.vision.position_model import read_labels

ROW = {"id": "1", "key": "w", "position": "clinch", "control": "none", "source": "person", "blind": False}


def write(tmp_path, rows):
    path = tmp_path / "c.jsonl"
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n")
    return path


def test_undo_removes_exactly_its_target_and_restores_the_earlier_label(tmp_path):
    rows = [
        ROW,
        {**ROW, "id": "2", "position": "ground"},
        {"id": "3", "undo": "2"},
        {"id": "4", "undo": "nope"},
    ]
    path = write(tmp_path, rows)
    assert [r["id"] for r in labels.live(path)] == ["1"]
    assert labels.active(path)["w"]["position"] == "clinch"
    assert labels.events(tmp_path / "none.jsonl") == []


def test_blind_repeats_stay_distinguishable(tmp_path):
    path = write(tmp_path, [ROW, {**ROW, "id": "2", "key": "r:w", "blind": True}])
    assert [labels.is_blind(r) for r in labels.live(path)] == [False, True]


def test_corrupt_rows_are_skipped_with_a_warning(tmp_path, caplog):
    bad = [
        {"id": "x", "position": "clinch", "source": "person"},
        {"id": "y", "undo": 3},
        "[1]",
        "{",
        {**ROW, "id": 5},
    ]
    path = write(tmp_path, [ROW, *bad])
    assert [r["id"] for r in labels.events(path)] == ["1"]
    assert caplog.text.count("Skipping corrupt contact label") == 5


def test_every_reader_skips_rows_the_writer_would_skip(tmp_path):
    # Before, read_labels/read_rows raised KeyError on a row without a key, and kept a non-string undo target.
    path = write(
        tmp_path, [ROW, {"id": "2", "position": "clinch", "source": "person"}, {"id": "3", "undo": 1}]
    )
    assert read_labels(path) == read_rows(path) == [ROW]


def test_a_later_non_person_row_does_not_shadow_a_person_label(tmp_path):
    path = write(tmp_path, [ROW, {**ROW, "id": "2", "source": "proposal"}])
    assert labels.active(path)["w"]["id"] == "2"  # raw log view
    assert read_labels(path) == read_rows(path) == [ROW]  # training views keep the person's label


@pytest.mark.parametrize("n", [0, 1])
def test_empty_and_blank_files(tmp_path, n):
    path = write(tmp_path, [""] * n)
    assert labels.live(path) == []
