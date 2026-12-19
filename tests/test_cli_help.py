import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SCRIPTS = sorted(path.stem for path in (ROOT / "scripts").glob("ufc_*.py"))


@pytest.mark.parametrize("script", SCRIPTS)
def test_cli_help(script):
    proxy = "http://127.0.0.1:0"
    env = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        value = "" if key == "no_proxy" else proxy
        env[key] = env[key.upper()] = value

    before = DATA.exists(), set(DATA.rglob("*"))
    result = subprocess.run(
        [sys.executable, "-m", f"scripts.{script}", "--help"],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert (DATA.exists(), set(DATA.rglob("*"))) == before
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower(), result.stdout
