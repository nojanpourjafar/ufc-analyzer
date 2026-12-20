import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def roomy_disk(monkeypatch):
    """Downloads refuse to start on a nearly full disk; tests must not depend on the machine's free space."""
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=100 * 1024**3))


def pytest_runtest_logreport(report):
    """On GitHub Actions, turn each failure into an annotation so it shows on the run summary."""
    if not os.environ.get("GITHUB_ACTIONS") or not report.failed:
        return
    path, line, _ = report.location
    crash = getattr(report.longrepr, "reprcrash", None)
    message = f"{report.nodeid} ({report.when}): {crash.message if crash else report.longreprtext[-500:]}"
    message = message.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
    print(f"\n::error file={path},line={(line or 0) + 1}::{message}", flush=True)


# Hand labels, pick history and published pages must never be touched by a test run.
_ROOT = Path(__file__).resolve().parent.parent
_GUARDED = ("data", "docs", "predictions", "dashboard")
_NOISE = {"__pycache__", ".pytest_cache", ".DS_Store"}
_before: dict[str, tuple[int, int]] = {}


def _snapshot() -> dict[str, tuple[int, int]]:
    """(size, mtime_ns) per file; stat only, never reads content."""
    snap = {}
    for top in _GUARDED:
        for dirpath, dirs, files in os.walk(_ROOT / top):
            dirs[:] = [d for d in dirs if d not in _NOISE]
            for name in files:
                if name in _NOISE:
                    continue
                path = os.path.join(dirpath, name)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                snap[os.path.relpath(path, _ROOT)] = (st.st_size, st.st_mtime_ns)
    return snap


def _appended(path, after):
    """The running labeler appends to its logs while tests run; growth there is not a test's doing."""
    return path.startswith(os.path.join("data", "labels", "")) and after[path][0] > _before[path][0]


def pytest_sessionstart(session):
    if not hasattr(session.config, "workerinput"):  # xdist workers skip; the controller checks
        _before.update(_snapshot())


def pytest_sessionfinish(session, exitstatus):
    if hasattr(session.config, "workerinput") or not _before:
        return
    after = _snapshot()
    changed = sorted(
        p for p in _before.keys() & after.keys() if _before[p] != after[p] and not _appended(p, after)
    )
    added = sorted(after.keys() - _before.keys())
    removed = sorted(_before.keys() - after.keys())
    if not (changed or added or removed):
        return
    lines = ["", "TEST RUN MODIFIED THE REAL REPO (data/, docs/, predictions/, dashboard/):"]
    for label, paths in (("changed", changed), ("added", added), ("removed", removed)):
        lines += [f"  {label}: {p}" for p in paths]
    print("\n".join(lines))
    session.exitstatus = 1
