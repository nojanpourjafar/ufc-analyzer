import http.client
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _fetch_script():
    spec = importlib.util.spec_from_file_location("ufc_fetch_script", ROOT / "scripts" / "ufc_fetch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("error", [ConnectionResetError("reset"), http.client.IncompleteRead(b"x")])
def test_fetch_reports_a_dropped_connection_cleanly(monkeypatch, tmp_path, error):
    mod = _fetch_script()

    def boom(_dir):
        raise error

    monkeypatch.setattr(mod, "fetch_all", boom)
    monkeypatch.setattr(sys, "argv", ["ufc_fetch.py", "--data-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="^Download failed") as exc:
        mod.main()
    assert "Download failed" in str(exc.value)
