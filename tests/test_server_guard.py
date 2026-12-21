import http.client
import json
import socket
import time
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from scripts import ufc_proof, ufc_ringside


@contextmanager
def serve(handler, fight=None):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.host = f"127.0.0.1:{server.server_port}"
    server.fight = fight
    Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def ask(server, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    conn.request(method, path, body, headers or {})
    r = conn.getresponse()
    out = r.status, r.read().decode()
    conn.close()
    return out


@pytest.fixture
def ringside(tmp_path, monkeypatch):
    monkeypatch.setenv("UFC_CONTACT_LABELS", str(tmp_path / "contact.jsonl"))
    fight = SimpleNamespace(contact=True, key="contact", names=[], plan=[], fights={})
    with serve(ufc_ringside.Handler, fight) as server:
        yield server


def same_origin(server):
    return {"Origin": "http://" + server.host}


def test_foreign_host_is_refused_on_get_and_post(ringside):
    assert ask(ringside, "GET", "/state", {"Host": "evil.com"})[0] == 403
    post = {**same_origin(ringside), "Host": "evil.com"}
    assert ask(ringside, "POST", "/next", post, "{}")[0] == 403


def test_foreign_origin_post_is_refused(ringside):
    for origin in ("http://evil.com", "null"):
        assert ask(ringside, "POST", "/next", {"Origin": origin}, "{}")[0] == 403
    assert ask(ringside, "POST", "/next", None, "{}")[0] == 403


def test_cross_site_get_is_refused(ringside):
    for name, value in (("Sec-Fetch-Site", "cross-site"), ("Origin", "http://evil.com")):
        assert ask(ringside, "GET", "/bug?name=a.mp4&t=1", {name: value})[0] == 403
    assert ask(ringside, "GET", "/state", {"Sec-Fetch-Site": "same-site"})[0] == 403


def test_same_origin_requests_are_unchanged(ringside):
    assert ask(ringside, "GET", "/state") == (200, '{"names": {}}')
    assert ask(ringside, "GET", "/state", {"Sec-Fetch-Site": "same-origin"})[0] == 200
    assert ask(ringside, "GET", "/nope")[0] == 404
    localhost = {"Host": f"localhost:{ringside.server_port}"}
    assert ask(ringside, "GET", "/state", localhost)[0] == 200


def test_errors_are_4xx_without_exception_text(ringside):
    status, body = ask(ringside, "POST", "/save", same_origin(ringside), "[]")
    assert status == 400
    assert json.loads(body) == {"error": "Request failed"}
    status, body = ask(ringside, "POST", "/save", same_origin(ringside), "not json {")
    assert status == 400
    assert "Expecting" not in body and "line 1" not in body


def test_stalled_body_is_dropped_within_the_timeout(ringside, monkeypatch):
    monkeypatch.setattr(ufc_ringside.Handler, "timeout", 0.5)
    with socket.create_connection(("127.0.0.1", ringside.server_port)) as s:
        head = f"POST /next HTTP/1.1\r\nHost: {ringside.host}\r\nOrigin: http://{ringside.host}\r\n"
        s.sendall((head + "Content-Length: 1000\r\n\r\nabcde").encode())
        s.settimeout(5)
        began = time.time()
        reply = b""
        try:
            while chunk := s.recv(4096):  # the reply may arrive in pieces; read until the server closes
                reply += chunk
        except ConnectionResetError:  # Linux resets a socket closed with unread data; that still drops it
            reply = reply or b"408"
        assert time.time() - began < 3
        assert b"408" in reply and b"timed out" not in reply


def test_proof_server_checks_host_and_origin(tmp_path):
    with serve(ufc_proof.handler(tmp_path)) as server:
        assert ask(server, "GET", "/proof.data.js", {"Host": "evil.com"})[0] == 403
        assert ask(server, "GET", "/", {"Origin": "http://evil.com"})[0] == 403
        assert ask(server, "GET", "/proof.data.js", {"Sec-Fetch-Site": "cross-site"})[0] == 403
        assert ask(server, "GET", "/proof.data.js")[0] == 200
        assert ask(server, "GET", "/missing")[0] == 404


def test_page_messages_still_reach_the_page(ringside, monkeypatch):
    def off(self):
        raise ValueError("Paper ledger is off")

    monkeypatch.setattr(ufc_ringside.Handler, "get", off)
    assert ask(ringside, "GET", "/state") == (400, '{"error": "Paper ledger is off"}')

    def broken(self):
        raise KeyError("/Users/someone/secret/path")

    monkeypatch.setattr(ufc_ringside.Handler, "get", broken)
    status, body = ask(ringside, "GET", "/state")
    assert status == 400 and "secret" not in body
