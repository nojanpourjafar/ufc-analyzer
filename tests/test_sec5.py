import http.client
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest

from scripts import ufc_feedback as feedback
from scripts import ufc_ringside as screen

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("o", ["x", {"a": 1}, float("nan"), float("inf"), 1e9, True, [1]])
def test_bad_replay_offset_is_rejected_and_nothing_written(tmp_path, monkeypatch, o):
    monkeypatch.setattr(screen, "LABELS", tmp_path)
    with pytest.raises(ValueError, match="Invalid offset"):
        screen.save_mark("f", {"video": "a.mp4", "t": 1, "label": "moment", "o": o})
    assert (
        not (tmp_path / "ringside_marks.jsonl").exists()
        or not (tmp_path / "ringside_marks.jsonl").read_text()
    )
    assert (
        screen.save_mark("f", {"video": "a.mp4", "t": 1, "label": "moment", "o": 2.5})["replay_offset"] == 2.5
    )


def test_video_must_match_selected_video(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "LABELS", tmp_path)
    with pytest.raises(ValueError, match="Wrong video"):
        screen.save_mark("f", {"video": "b.mp4", "t": 1, "label": "moment"}, "a.mp4")
    assert screen.save_mark("f", {"video": "a.mp4", "t": 1, "label": "moment"}, "a.mp4")["video"] == "a.mp4"


def test_sixty_concurrent_posts_all_succeed(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "LABELS", tmp_path)
    server = screen.Server(("127.0.0.1", 0), screen.Handler)
    server.host = "127.0.0.1:" + str(server.server_port)
    server.fight = SimpleNamespace(key="f", start=0, names=["a", "b"])
    Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    body = json.dumps({"video": "a.mp4", "t": 1, "label": "moment"})

    def post(_):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        c.request("POST", "/ringside/mark", body, {"Origin": "http://" + server.host})
        status = c.getresponse().status
        c.close()
        return status

    try:
        with ThreadPoolExecutor(60) as pool:
            assert list(pool.map(post, range(60))) == [200] * 60
    finally:
        server.shutdown()
        server.server_close()
    assert len((tmp_path / "ringside_marks.jsonl").read_text().splitlines()) == 60


def test_data_paths_do_not_depend_on_cwd(tmp_path, monkeypatch):
    code = "from scripts import ufc_ringside as s, ufc_feedback as f; print(s.LABELS); print(f.ROOT)"
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={"PYTHONPATH": str(REPO), "PATH": ""},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == [str(REPO / "data" / "labels"), str(REPO / "data")]
    monkeypatch.setenv("UFC_CONTACT_LABELS", str(tmp_path / "c.jsonl"))
    assert feedback.contact_path() == tmp_path / "c.jsonl"


def test_huge_integer_offset_is_rejected_not_crashing(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "LABELS", tmp_path)
    with pytest.raises(ValueError, match="Invalid offset"):
        screen.save_mark("f", {"video": "a.mp4", "t": 1, "label": "moment", "o": 10**309})
