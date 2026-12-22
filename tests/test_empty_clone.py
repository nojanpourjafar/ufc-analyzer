import importlib.util

"""On a checkout with no data, scripts stop with one line naming the gap and the command that fills it."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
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
    (["ufc_census.py"], "ufc_fightvision add"),
    (["ufc_windows.py"], "ufc_fightvision add"),
    (["ufc_fightvision.py", "cache", "x"], "ufc_fightvision add"),
    (["ufc_containment.py", "score", "x"], "ufc_fightvision add"),
    (["ufc_clip_demo.py", "x", "1", "2"], "ufc_fightvision add"),
    (["ufc_context.py", "--date", "2026-01-01", "--a", "A B", "--b", "C D"], "ufc_inplay.py fetch"),
    (["ufc_ringside.py", "--contact", "--port", "0"], "ufc_fightvision add"),
    (["ufc_inplay.py", "train-all"], "ufc_inplay.py fetch"),
    (["ufc_replay_page.py"], "ufc_inplay.py espn 2026"),
    (["ufc_predict.py", "A B", "C D"], "ufc_fetch.py"),
    (["ufc_backtest.py"], "ufc_fetch.py"),
    (["ufc_vision.py", "nope.mp4", "--boxes", "1", "1", "2", "2", "5", "5", "2", "2"], "local video"),
]

# Scripts that import an optional extra before they can look for data.
NEEDS = {"ufc_vision.py": "cv2", "ufc_clip_demo.py": "cv2", "ufc_charts.py": "matplotlib"}


def _run_empty(argv, cwd):
    (cwd / "data").mkdir()
    env = {**os.environ, "PYTHONPATH": str(REPO), "MPL_IGNORE_SYSTEM_FONTS": "1"}
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / argv[0]), *argv[1:]],
        check=False,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Every runnable script starts at once in its own empty directory; each test collects its own."""
    with ThreadPoolExecutor() as pool:
        yield {
            argv[0]: pool.submit(_run_empty, argv, tmp_path_factory.mktemp(argv[0]))
            for argv, _ in CASES
            if not (NEEDS.get(argv[0]) and importlib.util.find_spec(NEEDS[argv[0]]) is None)
        }


@pytest.mark.parametrize(("argv", "fix"), CASES, ids=[c[0][0] for c in CASES])
def test_missing_data_is_one_line(argv, fix, runs):
    extra = NEEDS.get(argv[0])
    if extra and importlib.util.find_spec(extra) is None:
        pytest.skip(f"needs the optional {extra} package")
    p = runs[argv[0]].result()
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
