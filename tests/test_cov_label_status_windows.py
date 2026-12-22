import json

import pytest

from scripts import ufc_label_status as ls
from scripts import ufc_windows as uw


def test_pace_ignores_garbage_missing_file_and_machine_saves(tmp_path):
    assert ls.pace(tmp_path / "none.jsonl")["saves"] == 0
    path = tmp_path / "c.jsonl"
    rows = [{"id": str(i), "source": "person", "received": 1000 + 10 * i, "key": f"k{i}"} for i in range(3)]
    rows.append({"id": "m", "source": "model", "received": 5, "key": "m"})
    path.write_text("not json\n" + "\n".join(json.dumps(r) for r in rows) + "\n{broken")
    out = ls.pace(path)
    assert out["saves"] == 3 and out["median_seconds"] == 10


def test_pace_splits_sessions_on_long_silence(tmp_path):
    path = tmp_path / "c.jsonl"
    stamps = [0, 10, 20, 5000, 5010]
    path.write_text(
        "".join(
            json.dumps({"id": str(i), "key": f"k{i}", "source": "person", "received": t}) + "\n"
            for i, t in enumerate(stamps)
        )
    )
    out = ls.pace(path)
    assert out["sessions"] == 2 and out["median_seconds"] == 10


def test_render_and_main_on_empty_inputs(tmp_path, capsys):
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"windows": [], "repeats": []}))
    (tmp_path / "none.jsonl").touch()
    ls.main(["--labels", str(tmp_path / "none.jsonl"), "--audit", str(audit)])
    text = capsys.readouterr().out
    assert "Pace: not enough saves" in text and "cannot estimate" in text
    ls.main(["--labels", str(tmp_path / "none.jsonl"), "--audit", str(audit), "--json"])
    assert json.loads(capsys.readouterr().out)["hours_left"] is None


def test_clock_counts_only_live_time():
    at = uw.clock_of([(10, 20), (100, 700)], length=300)
    assert at(5) is None and at(20) is None and at(1000) is None
    assert at(10) == (1, 0.0)
    assert at(110) == (1, 20.0)  # 10 s of the first interval + 10 s into the second
    assert at(100 + 290)[0] == 2  # 10 + 290 live seconds crosses the round boundary
    assert at(100) == (1, 10.0)


def test_load_tracks_returns_none_without_a_cache():
    assert uw.load_tracks({"live": [], "sha256": "x", "boxes": []}) is None


def index(tmp_path):
    """A stand-in footage index file; load_index itself is patched in these tests."""
    path = tmp_path / "index.json"
    path.write_text("[]")
    return ["--index", str(path)]


def test_main_lists_stale_fights_and_exits_nonzero(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(uw, "load_index", lambda path: [{"fight_id": "f1"}, {"fight_id": "f2", "boxes": 1}])
    monkeypatch.setattr(uw, "read_labels", lambda path, **_: [])
    monkeypatch.setattr(uw, "load_tracks", lambda item, pose: None)
    rc = uw.main(
        [*index(tmp_path), "--out", str(tmp_path), "--labels", str(tmp_path / "l.jsonl"), "--fight", "f1"]
    )
    out = capsys.readouterr().out
    assert rc == 1 and "no current cache for f1" in out and "f2" not in out
    assert (tmp_path / "windows").is_dir()


@pytest.mark.parametrize("fights", [[]])
def test_main_with_nothing_indexed_succeeds(tmp_path, monkeypatch, fights):
    monkeypatch.setattr(uw, "load_index", lambda path: fights)
    monkeypatch.setattr(uw, "read_labels", lambda path, **_: [])
    assert uw.main([*index(tmp_path), "--out", str(tmp_path), "--labels", str(tmp_path / "l.jsonl")]) == 0
