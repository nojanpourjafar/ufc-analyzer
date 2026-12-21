import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(tmp_path, module, *args):
    return subprocess.run(
        [sys.executable, "-m", f"scripts.{module}", *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.fixture
def junk(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    return bad


def clean_failure(result):
    assert result.returncode != 0
    assert "Traceback" not in result.stderr, result.stderr[-400:]


def test_inplay_score_reports_a_missing_or_malformed_file(tmp_path, junk):
    clean_failure(run(tmp_path, "ufc_inplay", "score", tmp_path / "none.json"))
    clean_failure(run(tmp_path, "ufc_inplay", "score", junk))


def test_monitor_rejects_a_missing_source_without_a_traceback(tmp_path):
    clean_failure(run(tmp_path, "ufc_monitor", tmp_path / "none.mp4"))


def test_malformed_footage_index_is_reported_not_crashed(tmp_path, junk):
    labels = tmp_path / "contact.jsonl"
    labels.write_text("")
    clean_failure(run(tmp_path, "ufc_windows", "--index", junk, "--labels", labels, "--out", tmp_path / "o"))
    clean_failure(
        run(tmp_path, "ufc_train_position", "--videos", junk, "--labels", labels, "--out", tmp_path / "m")
    )


def test_label_status_reports_a_malformed_audit_file(tmp_path, junk):
    labels = tmp_path / "contact.jsonl"
    labels.write_text("")
    clean_failure(run(tmp_path, "ufc_label_status", "--labels", labels, "--audit", junk))


@pytest.mark.parametrize("contents", ["[]", "{}"])
def test_inplay_score_rejects_wrong_json_shape(tmp_path, contents):
    path = tmp_path / "score.json"
    path.write_text(contents)
    result = run(tmp_path, "ufc_inplay", "score", path)
    clean_failure(result)
    assert len(result.stderr.splitlines()) == 1
    assert "expected" in result.stderr


@pytest.mark.parametrize(
    "contents", ["[]", "{}", '{"windows": {}, "repeats": []}', '{"windows": [], "repeats": {}}']
)
def test_label_status_rejects_wrong_json_shape(tmp_path, contents):
    audit = tmp_path / "audit.json"
    audit.write_text(contents)
    result = run(tmp_path, "ufc_label_status", "--labels", tmp_path / "contact.jsonl", "--audit", audit)
    clean_failure(result)
    assert len(result.stderr.splitlines()) == 1
    assert "expected" in result.stderr
