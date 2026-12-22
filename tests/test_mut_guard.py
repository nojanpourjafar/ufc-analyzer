"""Mutation-driven checks for the request guard, index validation, cache loading and atomic writes."""

import fcntl
import http.client
import json
import os
import socket
import stat
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import http_guard, ufc_containment, ufc_feedback, ufc_ringside
from ufc_analyzer import live
from ufc_analyzer.vision import danger, dataset

PORT = 5123
GOOD = {"Host": f"127.0.0.1:{PORT}"}


# ---- Host / Origin / Sec-Fetch-Site ----------------------------------------------------------


@pytest.mark.parametrize("name", ["127.0.0.1", "localhost", "[::1]"])
def test_each_loopback_name_with_the_right_port_is_served(name):
    assert http_guard.refused({"Host": f"{name}:{PORT}"}, PORT, False) is False
    assert http_guard.refused({"Host": f"{name}:{PORT}"}, str(PORT), False) is False


@pytest.mark.parametrize(
    "host",
    [
        None,
        "",
        "evil.com",
        "127.0.0.1",
        f"127.0.0.1:{PORT + 1}",
        f"127.0.0.1:{PORT}0",
        f"127.0.0.1:{PORT}.evil.com",
        f"evil.com:{PORT}",
        f"xlocalhost:{PORT}",
        f"LOCALHOST:{PORT}",
        f"127.0.0.1:{PORT} ",
        f"0.0.0.0:{PORT}",
    ],
)
def test_any_other_host_is_refused(host):
    headers = {} if host is None else {"Host": host}
    assert http_guard.refused(headers, PORT, False) is True


def test_post_needs_an_origin_but_get_does_not():
    assert http_guard.refused(GOOD, PORT, False) is False
    assert http_guard.refused(GOOD, PORT, True) is True
    assert http_guard.refused({**GOOD, "Origin": f"http://127.0.0.1:{PORT}"}, PORT, True) is False


@pytest.mark.parametrize(
    "origin",
    [
        "",
        "null",
        "http://evil.com",
        f"https://127.0.0.1:{PORT}",
        f"http://127.0.0.1:{PORT}/",
        f"http://localhost:{PORT}",
        f"http://127.0.0.1:{PORT + 1}",
        f"HTTP://127.0.0.1:{PORT}",
    ],
)
@pytest.mark.parametrize("post", [False, True])
def test_an_origin_other_than_the_host_is_refused_even_on_get(origin, post):
    assert http_guard.refused({**GOOD, "Origin": origin}, PORT, post) is True


@pytest.mark.parametrize("site", ["same-origin", "none"])
def test_same_origin_and_direct_navigation_pass(site):
    assert http_guard.refused({**GOOD, "Sec-Fetch-Site": site}, PORT, False) is False


@pytest.mark.parametrize("site", ["cross-site", "same-site", "", "Same-Origin", "NONE"])
def test_other_fetch_sites_are_refused(site):
    assert http_guard.refused({**GOOD, "Sec-Fetch-Site": site}, PORT, False) is True


def test_a_good_origin_does_not_excuse_a_cross_site_fetch():
    headers = {**GOOD, "Origin": f"http://127.0.0.1:{PORT}", "Sec-Fetch-Site": "cross-site"}
    assert http_guard.refused(headers, PORT, True) is True


# ---- refuse(): drain a small body, then 403 --------------------------------------------------


class Rfile:
    def __init__(self, data, fail=None):
        self.data, self.reads, self.fail = data, [], fail

    def read1(self, n):
        self.reads.append(n)
        if self.fail:
            raise self.fail
        chunk, self.data = self.data[: min(n, 3000)], self.data[min(n, 3000) :]
        return chunk


class Conn:
    def __init__(self):
        self.timeouts = []

    def gettimeout(self):
        return 7.0

    def settimeout(self, value):
        self.timeouts.append(value)


def fake(length, data=b"", fail=None):
    headers = {} if length is None else {"Content-Length": length}
    sent = []
    handler = SimpleNamespace(
        headers=SimpleNamespace(get=headers.get),
        connection=Conn(),
        rfile=Rfile(data, fail),
        send_error=sent.append,
    )
    return handler, sent


def test_a_small_body_is_read_to_the_end_before_the_403():
    handler, sent = fake("9000", b"x" * 9000)
    http_guard.refuse(handler)
    assert handler.rfile.data == b""
    assert handler.rfile.reads[0] == 9000 and sent == [403]


def test_the_cap_is_inclusive_at_512000_and_exclusive_above():
    handler, sent = fake("512000", b"x" * 512000)
    http_guard.refuse(handler)
    assert handler.rfile.data == b"" and sent == [403]
    handler, sent = fake("512001", b"x" * 512001)
    http_guard.refuse(handler)
    assert handler.rfile.reads == [] and sent == [403]


@pytest.mark.parametrize("length", [None, "", "0", "-5", "abc", "1.5"])
def test_no_valid_length_means_nothing_is_read(length):
    handler, sent = fake(length, b"x" * 10)
    http_guard.refuse(handler)
    assert handler.rfile.reads == [] and sent == [403]


def test_the_socket_timeout_is_restored_even_when_the_read_fails():
    for failure in (TimeoutError(), None):
        handler, sent = fake("10", b"x" * 10, fail=failure)
        http_guard.refuse(handler)
        assert handler.connection.timeouts[-1] == 7.0 and sent == [403]


def test_an_empty_read_ends_the_drain():
    handler, sent = fake("100", b"")
    http_guard.refuse(handler)
    assert len(handler.rfile.reads) == 1 and sent == [403]


def test_the_drain_has_a_two_second_deadline(monkeypatch):
    def run(ticks, length):
        clock = iter(ticks)
        monkeypatch.setattr(http_guard.time, "monotonic", lambda: next(clock))
        handler, sent = fake(length, b"x" * int(length))
        http_guard.refuse(handler)
        assert sent == [403]
        return handler

    assert run([100.0, 100.5, 0, 0], "100").connection.timeouts[0] == pytest.approx(1.5)
    assert len(run([0.0, 0.5, 2.0, 2.0], "5000").rfile.reads) == 1  # nothing left: stop, do not read again
    assert run([0.0, 2.0], "5000").rfile.reads == []


# ---- the real handler ------------------------------------------------------------------------


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setenv("UFC_CONTACT_LABELS", str(tmp_path / "contact.jsonl"))
    calls = []

    def get(self):
        calls.append("get")
        self.send({"ok": 1})

    def post(self):
        calls.append("post")
        self.send({"ok": 1})

    monkeypatch.setattr(ufc_ringside.Handler, "get", get)
    monkeypatch.setattr(ufc_ringside.Handler, "post", post)
    server = ThreadingHTTPServer(("127.0.0.1", 0), ufc_ringside.Handler)
    server.host = f"127.0.0.1:{server.server_port}"
    server.fight = SimpleNamespace(contact=True, key="contact", names=[], plan=[], fights={})
    Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    server.calls = calls
    yield server
    server.shutdown()
    server.server_close()


def ask(server, method, headers, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    conn.putrequest(method, "/x", skip_host=True)
    for key, value in headers.items():
        conn.putheader(key, value)
    conn.putheader("Content-Length", str(len(body or b"")))
    conn.endheaders(body)
    status = conn.getresponse().status
    conn.close()
    return status


def test_handler_serves_good_get_and_post_and_runs_the_work(served):
    host = {"Host": served.host}
    assert ask(served, "GET", host) == 200
    assert ask(served, "POST", {**host, "Origin": "http://" + served.host}, b"{}") == 200
    assert served.calls == ["get", "post"]


def test_handler_refuses_before_any_work_runs(served):
    host = {"Host": served.host}
    port = served.server_port
    assert ask(served, "GET", {"Host": f"evil.com:{port}"}) == 403
    assert ask(served, "GET", {"Host": f"127.0.0.1:{port + 1}"}) == 403
    assert ask(served, "GET", {**host, "Sec-Fetch-Site": "cross-site"}) == 403
    assert ask(served, "GET", {**host, "Origin": "http://evil.com"}) == 403
    assert ask(served, "POST", host, b"{}") == 403
    assert ask(served, "POST", {**host, "Origin": "http://evil.com"}, b"{}") == 403
    assert served.calls == []


def raw_post(server, length, body=b""):
    conn = socket.create_connection(("127.0.0.1", server.server_port), timeout=3)
    head = (
        f"POST /next HTTP/1.1\r\nHost: {server.host}\r\nOrigin: http://{server.host}\r\n"
        f"Content-Length: {length}\r\nConnection: close\r\n\r\n"
    )
    conn.sendall(head.encode() + body)
    out = b""
    while chunk := conn.recv(4096):
        out += chunk
    conn.close()
    return out.split(b" ", 2)[1], out.split(b"\r\n\r\n", 1)[1]


@pytest.fixture
def real(tmp_path, monkeypatch):
    monkeypatch.setenv("UFC_CONTACT_LABELS", str(tmp_path / "contact.jsonl"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), ufc_ringside.Handler)
    server.host = f"127.0.0.1:{server.server_port}"
    server.fight = SimpleNamespace(contact=True, key="contact", names=[], plan=[], fights={})
    Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("length", [0, 512001, -1])
def test_post_body_size_outside_the_cap_is_rejected_without_reading(real, length):
    code, body = raw_post(real, length)
    assert code == b"400" and b"Invalid request size" in body


def test_post_body_of_exactly_the_cap_is_read(real):
    _code, body = raw_post(real, 512000, b" " * 512000)
    assert b"Invalid request size" not in body


# ---- fight ids in the footage index ----------------------------------------------------------


def entry(fight, path):
    return {
        "fight_id": fight,
        "path": path,
        "athlete_ids": ["a", "b"],
        "source": "s",
        "license": "s",
        "date": "2024-01-01",
        "start_offset": 0,
    }


def index_of(tmp_path, fights, videos=None):
    rows = []
    for n, fight in enumerate(fights):
        (tmp_path / f"{n}.mp4").write_bytes((videos or {}).get(n, b"video%d" % n))
        rows.append(entry(fight, f"{n}.mp4"))
    path = tmp_path / "index.json"
    path.write_text(json.dumps(rows))
    return path


@pytest.mark.parametrize("bad", ["a/b", "a\\b", "/abs", "\\abs", "..", ".hidden", "../x", "x/..", "..\\x"])
def test_path_like_fight_ids_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="plain name"):
        dataset.load_index(index_of(tmp_path, [bad]))


def test_plain_fight_ids_with_dots_inside_are_fine(tmp_path):
    assert [i["fight_id"] for i in dataset.load_index(index_of(tmp_path, ["a.b", "UFC-1_x"]))] == [
        "UFC-1_x",
        "a.b",
    ]


def test_duplicate_fight_ids_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Duplicate fight"):
        dataset.load_index(index_of(tmp_path, ["f", "f"]))


def test_a_second_copy_of_the_same_video_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Duplicate video"):
        dataset.load_index(index_of(tmp_path, ["f", "g"], {0: b"same", 1: b"same"}))


def test_empty_or_missing_video_is_rejected(tmp_path):
    path = index_of(tmp_path, ["f"], {0: b""})
    with pytest.raises(ValueError, match="Missing or empty"):
        dataset.load_index(path)
    (tmp_path / "0.mp4").unlink()
    with pytest.raises(ValueError, match="Missing or empty"):
        dataset.load_index(path)


def edit(tmp_path, **changes):
    path = index_of(tmp_path, ["f"])
    rows = json.loads(path.read_text())
    rows[0].update(changes)
    path.write_text(json.dumps(rows))
    return path


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"date": "2024-1-1"}, "Invalid"),
        ({"date": "1992-12-31"}, "Invalid fight date"),
        ({"date": "20240101"}, "Invalid"),
        ({"date": "2027-01-01"}, "sealed"),
        ({"athlete_ids": ["a", "a"]}, "two distinct"),
        ({"athlete_ids": ["a"]}, "two distinct"),
        ({"start_offset": -1}, "start offset"),
        ({"start_offset": True}, "start offset"),
        ({"start_offset": float("inf")}, "start offset"),
        ({"license": " "}, "Invalid footage metadata"),
    ],
)
def test_bad_entries_are_rejected(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        dataset.load_index(edit(tmp_path, **changes))


def test_the_sealed_years_open_only_on_request(tmp_path):
    path = edit(tmp_path, date="2027-01-01")
    assert dataset.load_index(path, unseal=True)[0]["date"] == "2027-01-01"


# ---- cache loading never unpickles -----------------------------------------------------------


class Trap:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (Path.touch, (Path(self.marker),))


def trapped_archive(path, marker, keys):
    payload = {key: np.array([Trap(marker)], dtype=object) for key in keys}
    with path.open("wb") as stream:
        np.savez(stream, **payload)


def test_containment_cache_load_never_runs_pickled_code(tmp_path):
    path, marker = tmp_path / "f.npz", tmp_path / "ran"
    trapped_archive(path, marker, ("metadata", "times", "sizes", "images", "detections"))
    with pytest.raises(ValueError):
        ufc_containment._load_cache(path)
    assert not marker.exists()


# ---- atomic writes ---------------------------------------------------------------------------


def watch_replace(monkeypatch, fail):
    seen = []

    def replace(src, dst):
        seen.append((Path(src), Path(dst)))
        if fail:
            raise OSError("crash at the rename")
        return os.rename(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(Path, "replace", lambda self, dst: replace(self, dst))
    return seen


WRITERS = {
    "danger": lambda p: danger.write_atomic(p, "new"),
    "live": lambda p: live._replace_bytes(p, b"new"),
    "dataset": lambda p: dataset._write(p, "new"),
    "containment": lambda p: ufc_containment._save_cache(
        p, {"fight": "1", "boxes": [], "live": [], "frames": []}
    ),
}


@pytest.mark.parametrize("name", WRITERS)
def test_a_crash_at_the_rename_keeps_the_old_file_and_leaves_no_temp(tmp_path, monkeypatch, name):
    target = tmp_path / "out.dat"
    target.write_bytes(b"old")
    seen = watch_replace(monkeypatch, fail=True)
    with pytest.raises(OSError):
        WRITERS[name](target)
    assert target.read_bytes() == b"old"
    assert os.listdir(tmp_path) == ["out.dat"]
    assert len(seen) == 1 and seen[0][1] == target


@pytest.mark.parametrize("name", WRITERS)
def test_the_temp_file_sits_beside_the_target_and_nothing_else_is_left(tmp_path, monkeypatch, name):
    target = tmp_path / "sub" / "out.dat"
    target.parent.mkdir()
    seen = watch_replace(monkeypatch, fail=False)
    WRITERS[name](target)
    assert len(seen) == 1
    assert seen[0][0].parent == target.parent and seen[0][1] == target
    assert os.listdir(target.parent) == ["out.dat"] and os.listdir(tmp_path) == ["sub"]
    assert target.read_bytes()


def test_the_index_write_flushes_the_file_then_renames_then_flushes_the_directory(tmp_path, monkeypatch):
    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        events.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        real_fsync(fd)

    def replace(src, dst):
        events.append("rename")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    dataset._write(tmp_path / "split.json", {"a": 1})
    assert events == ["file", "rename", "dir"]
    assert json.loads((tmp_path / "split.json").read_text()) == {"a": 1}


def test_a_label_is_fsynced_after_it_is_written(tmp_path, monkeypatch):
    path = tmp_path / "labels.jsonl"
    synced = []
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(os.fstat(fd).st_size))
    with path.open("a+b") as stream:
        ufc_feedback.append_event(stream, {"id": "x"})
    assert synced == [len(b'{"id": "x"}\n')]


def test_a_torn_last_line_is_separated_from_the_next_label(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_bytes(b'{"id": "a"')
    with path.open("a+b") as stream:
        ufc_feedback.append_event(stream, {"id": "b"})
    assert path.read_bytes() == b'{"id": "a"\n{"id": "b"}\n'


# ---- the label file lock ---------------------------------------------------------------------


def second_writer_is_blocked(path):
    with path.open("rb") as other:
        try:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def test_locked_file_holds_an_exclusive_lock_until_it_closes(tmp_path):
    path = tmp_path / "d" / "labels.jsonl"
    with ufc_feedback.locked_file(path):
        assert second_writer_is_blocked(path)
    assert not second_writer_is_blocked(path)


def test_a_reader_waits_while_a_label_is_being_appended(tmp_path, monkeypatch):
    path = tmp_path / "contact.jsonl"
    monkeypatch.setenv("UFC_CONTACT_LABELS", str(path))
    state = {}

    def spy(stream, row):
        with path.open("rb") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)
                state["shared"] = True
            except BlockingIOError:
                state["shared"] = False

    monkeypatch.setattr(ufc_feedback, "append_event", spy)
    ufc_feedback._contact_append({"id": "a" * 32}, "a" * 32)
    assert state == {"shared": False}
    assert not second_writer_is_blocked(path)
