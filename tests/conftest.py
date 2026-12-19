import os
import shutil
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
