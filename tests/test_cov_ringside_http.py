import http.client
import json
from http.server import ThreadingHTTPServer
from io import BytesIO
from threading import Thread
from types import SimpleNamespace

import pytest

from scripts import ufc_ringside as screen


@pytest.fixture
def serve(tmp_path):
    servers = []

    def start(fight):
        server = ThreadingHTTPServer(("127.0.0.1", 0), screen.Handler)
        server.host = "127.0.0.1:" + str(server.server_port)
        server.fight = fight
        server.source = None
        servers.append(server)
        Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return server

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def call(server, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    conn.request(method, path, body=body, headers=headers or {})
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r.status, dict(r.getheaders()), data


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "v.mp4"
    path.write_bytes(bytes(range(100)))
    return path


def test_video_ranges(serve, clip):
    s = serve(SimpleNamespace(player={"a": 1}, path=clip, key="k"))
    status, _, body = call(s, "GET", "/video")
    assert status == 200 and len(body) == 100
    status, h, body = call(s, "GET", "/video", headers={"Range": "bytes=10-19"})
    assert status == 206 and body == bytes(range(10, 20)) and h["Content-Range"] == "bytes 10-19/100"
    status, _, body = call(s, "GET", "/video", headers={"Range": "bytes=-5"})
    assert status == 206 and body == bytes(range(95, 100))
    assert call(s, "GET", "/video", headers={"Range": "bytes=500-"})[0] == 416
    assert call(s, "GET", "/video", headers={"Range": "bytes=20-10"})[0] == 416
    # a malformed range is unsatisfiable, never an exception or the whole file
    assert call(s, "GET", "/video", headers={"Range": "bytes=abc"})[0] == 416
    assert call(s, "GET", "/video", headers={"Range": "bytes=-"})[0] == 416


def test_player_and_contact_modes_serve_only_known_paths(serve, clip):
    s = serve(SimpleNamespace(player={"a": 1}, path=clip, key="k"))
    assert json.loads(call(s, "GET", "/state")[2]) == {"a": 1}
    assert call(s, "GET", "/state")[1]["X-Content-Type-Options"] == "nosniff"
    assert call(s, "GET", "/etc/passwd")[0] == 404
    assert call(s, "GET", "/favicon.ico")[0] == 204
    c = serve(
        SimpleNamespace(contact=True, key="contact", fights={"f1": {"names": ["A", "B"], "path": clip}})
    )
    assert json.loads(call(c, "GET", "/state")[2]) == {"names": {"f1": ["A", "B"]}}
    assert call(c, "GET", "/video?f1")[0] == 200
    assert call(c, "GET", "/video?../../x")[0] == 404
    assert call(c, "GET", "/nope")[0] == 404


def test_review_mode_and_bug_input_validation(serve):
    s = serve(SimpleNamespace(review=True, key="k", names=["A", "B"]))
    assert json.loads(call(s, "GET", "/state")[2]) == {"review": True, "fight": "k", "names": ["A", "B"]}
    assert call(s, "GET", "/bug?name=x&t=notanumber")[0] == 400
    assert call(s, "GET", "/missing")[0] == 404


def test_foreign_host_origin_and_bad_bodies_are_refused(serve):
    s = serve(SimpleNamespace(player={}, path=None, key="k", ledger=None))
    assert call(s, "GET", "/state", headers={"Host": "evil.example"})[0] == 403
    assert call(s, "POST", "/paper/buy", body=b"{}")[0] == 403  # no Origin
    ok = {"Origin": "http://" + s.host, "Content-Type": "application/json"}
    assert call(s, "POST", "/paper/buy", body=b"", headers=ok)[0] == 400  # empty body
    status, _, body = call(s, "POST", "/paper/buy", body=b"{}", headers=ok)
    assert status == 400 and json.loads(body) == {"error": "Paper ledger is off"}
    status, _, body = call(s, "POST", "/paper/buy", body=b"{not json", headers=ok)
    assert status == 400 and json.loads(body) == {"error": "Request failed"}


@pytest.mark.parametrize(
    ("method", "path", "request_headers", "status", "cache", "frame"),
    [
        ("GET", "/video", "", 200, "no-store", None),
        ("GET", "/video", "Range: bytes=10-19\r\n", 206, "no-store", None),
        ("GET", "/video", "Range: bytes=500-\r\n", 416, None, None),
        ("GET", "/", "", 200, "no-store", "DENY"),
        ("GET", "/state", "", 200, "no-store", "DENY"),
        ("GET", "/favicon.ico", "", 204, None, None),
        ("GET", "/missing", "", 404, None, None),
        ("PATCH", "/", "", 501, None, None),
    ],
)
def test_response_security_headers(clip, method, path, request_headers, status, cache, frame):
    host = "127.0.0.1:8000"
    request = f"{method} {path} HTTP/1.0\r\nHost: {host}\r\n{request_headers}\r\n".encode()
    output = BytesIO()
    connection = SimpleNamespace(
        makefile=lambda *_: BytesIO(request), sendall=output.write, settimeout=lambda _: None
    )
    fight = SimpleNamespace(player={"a": 1}, path=clip, key="k")
    screen.Handler(connection, ("127.0.0.1", 2020), SimpleNamespace(host=host, fight=fight))
    response = http.client.HTTPResponse(SimpleNamespace(makefile=lambda *_: BytesIO(output.getvalue())))
    response.begin()
    assert response.status == status
    assert response.headers.get_all("X-Content-Type-Options") == ["nosniff"]
    assert response.headers.get("Cache-Control") == cache
    assert response.headers.get("X-Frame-Options") == frame
