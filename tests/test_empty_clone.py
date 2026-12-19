"""On a checkout with no data, scripts stop with one line naming the gap and the command that fills it."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CASES = [
    (
        ["ufc_label_status.py", "--audit", "data/labels/audit.json", "--labels", "data/labels/c.jsonl"],
        "ufc_ringside --contact",
    ),
    (["ufc_e2e.py"], "INPLAY.md"),
    (
        ["ufc_train_position.py", "--videos", "data/videos/index.json", "--labels", "data/labels/c.jsonl"],
        "INPLAY.md",
    ),
    (["ufc_fight_state.py"], "ufc_inplay.py fetch"),
    (["ufc_charts.py", "--data-dir", "data"], "ufc_fetch.py"),
]


@pytest.mark.parametrize(("argv", "fix"), CASES, ids=[c[0][0] for c in CASES])
def test_missing_data_is_one_line(tmp_path, argv, fix):
    (tmp_path / "data").mkdir()
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    p = subprocess.run(
        [sys.executable, str(REPO / "scripts" / argv[0]), *argv[1:]],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p.returncode != 0
    assert "Traceback" not in p.stderr
    assert fix in p.stderr


def test_charts_help_needs_no_matplotlib(tmp_path):
    code = (
        "import runpy, sys; sys.modules['matplotlib'] = None; sys.argv = ['x', '--help']; "
        "runpy.run_path('scripts/ufc_charts.py', run_name='__main__')"
    )
    p = subprocess.run(
        [sys.executable, "-c", code], check=False, cwd=REPO, capture_output=True, text=True, timeout=60
    )
    assert p.returncode == 0 and "--data-dir" in p.stdout


def test_replay_names_the_archive_command(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    sys.path.insert(0, str(REPO))
    from scripts import ufc_ringside

    with pytest.raises(ValueError, match=r"python scripts/ufc_inplay\.py espn 2026"):
        ufc_ringside.replay_fight("nope")
