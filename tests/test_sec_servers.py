"""Local-web attacks on the loopback servers: rebinding, cross-site posts, traversal, odd bodies, HTML sinks."""

import re
import socket
from pathlib import Path
from threading import Lock, Thread
from types import SimpleNamespace

import pytest

from scripts import ufc_ringside as screen

UI = Path(__file__).resolve().parents[1] / "dashboard"


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "LABELS", tmp_path)
    monkeypatch.setenv("UFC_CONTACT_LABELS", str(tmp_path / "contact.jsonl"))
    # one object answers as a contact window labeler and as a marking screen
    fight = SimpleNamespace(
        contact=True,
        key="f",
        start=0,
        names=["a", "b"],
        plan=[],
        lock=Lock(),
        fights={"x": {"names": [], "path": tmp_path / "x.mp4"}},
    )
    s = screen.Server(("127.0.0.1", 0), screen.Handler)
    s.host = f"127.0.0.1:{s.server_port}"
    s.fight = fight
    Thread(target=s.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def status(s, head, body=b""):
    c = socket.create_connection(("127.0.0.1", s.server_port), timeout=5)
    c.sendall(head.replace("{h}", s.host).encode() + b"\r\nConnection: close\r\n\r\n" + body)
    out = b""
    while chunk := c.recv(4096):
        out += chunk
    c.close()
    return int(out.split(b" ", 2)[1])


def post(s, path, body, extra=""):
    head = (
        f"POST {path} HTTP/1.1\r\nHost: {{h}}\r\nOrigin: http://{{h}}\r\nContent-Length: {len(body)}{extra}"
    )
    return status(s, head, body)


@pytest.mark.parametrize(
    "host", ["127.0.0.1:{p}.evil.com", "127.0.0.1:{p}@evil.com", "127.0.0.1", "evil.com", "LOCALHOST:{p}"]
)
def test_lookalike_hosts_are_refused(server, host):
    host = host.replace("{p}", str(server.server_port))
    assert status(server, f"GET /state HTTP/1.1\r\nHost: {host}") == 403


def test_duplicate_host_and_absolute_uri_are_refused(server):
    assert status(server, "GET /state HTTP/1.1\r\nHost: evil.com\r\nHost: {h}") == 403
    assert status(server, "GET http://evil.com/state HTTP/1.1\r\nHost: evil.com") == 403
    assert status(server, "GET /state HTTP/1.0") == 403


def test_form_post_from_another_site_is_refused(server):
    # a cross-origin form post carries its own Origin and a "simple" content type
    head = "POST /save HTTP/1.1\r\nHost: {h}\r\nOrigin: https://evil.com\r\nContent-Type: text/plain\r\nContent-Length: 2"
    assert status(server, head, b"{}") == 403
    assert (
        status(server, head.replace("Origin: https://evil.com\r\n", "Sec-Fetch-Site: cross-site\r\n"), b"{}")
        == 403
    )


@pytest.mark.parametrize(
    "path",
    [
        "/video?../../etc/passwd",
        "/video?%2e%2e/%2e%2e/etc/passwd",
        "/../../etc/passwd",
        "/%2e%2e/ringside.js",
    ],
)
def test_traversal_serves_nothing(server, path):
    assert status(server, f"GET {path} HTTP/1.1\r\nHost: {{h}}") == 404


@pytest.mark.parametrize("length", ["-5", "abc", "99999999999", "0", "513000"])
def test_bad_content_length_is_a_client_error(server, length):
    assert (
        status(
            server, f"POST /save HTTP/1.1\r\nHost: {{h}}\r\nOrigin: http://{{h}}\r\nContent-Length: {length}"
        )
        == 400
    )


def test_chunked_body_without_length_is_a_client_error(server):
    head = "POST /save HTTP/1.1\r\nHost: {h}\r\nOrigin: http://{h}\r\nTransfer-Encoding: chunked"
    assert status(server, head, b"0\r\n\r\n") == 400


@pytest.mark.parametrize(
    "body", [b"[]", b"null", b"5", b'"x"', b"[" * 100000, b'{"key":["a"],"position":{}}', b"\xff\xfe"]
)
@pytest.mark.parametrize(
    "path", ["/save", "/undo", "/mark", "/queue", "/delay", "/ringside/mark", "/paper/buy"]
)
def test_json_of_the_wrong_shape_is_a_400_and_the_server_lives(server, path, body):
    assert post(server, path, body) in (400, 404)
    assert status(server, "GET /state HTTP/1.1\r\nHost: {h}") == 200


def test_pages_never_build_html_from_data():
    # every innerHTML in the pages is assigned a literal, so file names and labels cannot inject markup
    for page in UI.glob("*"):
        if page.suffix in (".html", ".js"):
            for assigned in re.findall(r"(?:innerHTML|outerHTML)\s*=\s*(.)", page.read_text()):
                assert assigned in "\"'`", page
            assert "document.write" not in page.read_text(), page
