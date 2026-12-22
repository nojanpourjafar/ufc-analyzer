import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Packages from the optional extras in pyproject.toml; the base test install has none of them.
OPTIONAL = {
    "PIL",
    "matplotlib",
    "cv2",
    "onnxruntime",
    "tokenizers",
    "torch",
    "xgboost",
    "catboost",
    "lightgbm",
}
SCRIPTS = sorted(path.stem for path in (ROOT / "scripts").glob("ufc_*.py"))


def _help(script):
    proxy = "http://127.0.0.1:0"
    env = {**os.environ, "MPL_IGNORE_SYSTEM_FONTS": "1"}
    for key in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        value = "" if key == "no_proxy" else proxy
        env[key] = env[key.upper()] = value

    return subprocess.run(
        [sys.executable, "-m", f"scripts.{script}", "--help"],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


@pytest.fixture(scope="module")
def helps():
    """Every script's --help runs at once; each test collects its own result."""
    with ThreadPoolExecutor() as pool:
        yield {script: pool.submit(_help, script) for script in SCRIPTS}


@pytest.mark.parametrize("script", SCRIPTS)
def test_cli_help(script, helps):
    """--help must answer at once: a script that starts real work instead hits the timeout."""
    result = helps[script].result()
    missing = re.search(r"No module named '([\w.]+)'", result.stderr)
    if result.returncode and missing and missing.group(1).split(".")[0] in OPTIONAL:
        pytest.skip(f"needs an optional extra ({missing.group(1)})")
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower(), result.stdout
