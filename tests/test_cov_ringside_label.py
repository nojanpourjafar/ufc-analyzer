"""Label-mode routes of the Ringside server: /frame, /mark, /queue, /pose, /bug, contact labels, live setup.

Real loopback servers on port 0, scratch label files only, no video decoding and no network."""

import http.client
import json
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import ufc_feedback as feedback
from scripts import ufc_ringside as screen

HASH = "a" * 64


def rid(n):
    return f"{n:032x}"


@pytest.fixture
def serve():
    servers = []

    def start(fight):
        server = ThreadingHTTPServer(("127.0.0.1", 0), screen.Handler)
        server.host = "127.0.0.1:" + str(server.server_port)
        server.fight = fight
        server.source = None
        server.video_lock = Lock()
        servers.append(server)
        Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return server

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def call(server, path, data=None, headers=None, raw=None):
    body = raw if raw is not None else None if data is None else json.dumps(data).encode()
    h = {"Origin": "http://" + server.host, **(headers or {})}
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        conn.request("GET" if body is None else "POST", path, body=body, headers=h)
        r = conn.getresponse()
        out = r.read()
    finally:
        conn.close()
    try:
        out = json.loads(out)
    except ValueError:
        pass
    return r.status, out


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    monkeypatch.setattr(screen, "LABELS", tmp_path / "labels")
    monkeypatch.setenv("UFC_CONTACT_LABELS", str(tmp_path / "contact.jsonl"))
    return tmp_path


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []


# ---- /mark and /queue on an indexed fight -------------------------------------------------


def indexed(repeat=False):
    player = {"repeat": repeat, "names": ["Red", "Blue"]}
    return SimpleNamespace(
        key="f", names=["Red", "Blue"], path=Path("v.mp4"), sha256=HASH, duration=100.0, player=player
    )


def test_mark_writes_exact_row_and_refuses_bad_input_without_writing(serve, scratch):
    s = serve(indexed())
    good = {"video": "v.mp4", "fighter": "A", "t": 3, "key": "p", "request_id": rid(1)}
    status, row = call(s, "/mark", good)
    assert status == 200
    [saved] = lines(scratch / "index_feedback.jsonl")
    assert saved == row
    assert (saved["fight"], saved["video"], saved["t"], saved["sha256"], saved["fighter"]) == (
        "f",
        "v.mp4",
        3,
        HASH,
        "A",
    )
    assert (saved["source"], saved["label"], saved["id"]) == ("person", "possible", rid(1))
    before = (scratch / "index_feedback.jsonl").read_bytes()
    bad = [
        {"video": "../v.mp4"},
        {"video": "sub/v.mp4"},
        {"video": ".."},
        {"video": ""},
        {"video": "other.mp4"},
        {"t": -1},
        {"t": 100},
        {"t": "3"},
        {"t": True},
        {"key": "zz"},
        {"repeat": "x"},
        {"fighter": "C"},
    ]
    for override in bad:
        status, out = call(s, "/mark", {**good, "request_id": rid(2), **override})
        assert status == 400 and "error" in out, override
    assert call(s, "/mark", {"video": "v.mp4"})[0] == 400  # missing fields
    assert call(s, "/mark", raw=b"{nope")[0] == 400
    assert call(s, "/mark", raw=b"")[0] == 400
    assert (scratch / "index_feedback.jsonl").read_bytes() == before


def test_queue_and_blind_repeat_review_modes(serve, scratch):
    s = serve(indexed())
    data = {"video": "v.mp4", "fighter": "A", "t": 3, "key": "p"}
    (scratch / "review_queue.json").write_text(json.dumps([{"fight": "f", "video": "v.mp4", "t": 20}]))
    assert call(s, "/queue", data)[1]["moments"] == [{"t": 20, "id": None}]
    assert call(s, "/queue", {"video": "x/../v.mp4"})[0] == 400
    assert call(s, "/queue", {"video": "other.mp4"})[0] == 400
    for t in range(10):
        assert call(s, "/mark", {**data, "key": "1", "t": t})[1]["label"] == "attempt"
    s.fight = indexed(repeat=True)
    status, q = call(s, "/queue", data)
    [moment] = q["moments"]
    assert status == 200 and set(moment) == {"id", "t"}
    answer = {**data, "key": "1", "t": moment["t"], "repeat": moment["id"], "request_id": rid(5)}
    path = scratch / "index_feedback.jsonl"
    before = path.read_bytes()
    # in blind-repeat mode a mark must name its moment, 'u' must say True, and nothing else is accepted
    for override in ({"repeat": None}, {"repeat": ""}, {"repeat": True}, {"key": "u", "repeat": "x"}):
        assert call(s, "/mark", {**answer, "request_id": rid(6), **override})[0] == 400, override
    assert path.read_bytes() == before
    status, row = call(s, "/mark", answer)
    assert status == 200 and row["repeat"] == moment["id"]
    assert call(s, "/mark", answer)[1] == row  # retried request id is idempotent
    assert len(lines(path)) == len(before.splitlines()) + 1
    assert call(s, "/mark", {**data, "key": "u", "repeat": True, "request_id": rid(7)})[0] == 200
    # outside review mode a repeat tag is refused
    s.fight = indexed()
    assert call(s, "/mark", {**answer, "request_id": rid(8)})[0] == 400


def test_concurrent_marks_never_tear_a_line(serve, scratch):
    s = serve(indexed())
    base = {"video": "v.mp4", "fighter": "A", "key": "p"}

    def save(n):
        return call(s, "/mark", {**base, "t": n % 90, "request_id": rid(100 + n)})[0]

    with ThreadPoolExecutor(2) as pool:
        assert set(pool.map(save, range(40))) == {200}
    rows = lines(scratch / "index_feedback.jsonl")  # json.loads fails on any torn line
    assert sorted(r["id"] for r in rows) == sorted(rid(100 + n) for n in range(40))


# ---- /frame -----------------------------------------------------------------------------------


def jpeg():
    cv2 = pytest.importorskip("cv2")
    ok, buf = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))
    assert ok
    return buf.tobytes()


def test_frame_route_resets_the_signal_on_a_new_source_or_a_clock_step_back(serve, monkeypatch):
    made = []

    class Fake:
        def __init__(self):
            made.append(self)
            self.times = []

        def __call__(self, frame, t):
            self.times.append(t)
            assert frame.shape == (8, 8, 3)
            return {"status": "experimental", "n": len(made), "t": t}

    monkeypatch.setattr(feedback, "Signal", Fake)
    s = serve(SimpleNamespace(key="k", names=["A", "B"], ledger=None))
    img = jpeg()
    h = {"Source": "cam", "Content-Type": "image/jpeg"}
    assert call(s, "/frame", raw=img, headers={**h, "Time": "1.0"})[1]["n"] == 1
    assert call(s, "/frame", raw=img, headers={**h, "Time": "2.0"})[1]["n"] == 1
    assert call(s, "/frame", raw=img, headers={**h, "Time": "1.5"})[1]["n"] == 2  # clock went back
    assert call(s, "/frame", raw=img, headers={**h, "Time": "2.0", "Source": "other"})[1]["n"] == 3
    assert len(made) == 3 and made[0].times == [1.0, 2.0]
    calls = len(made[0].times) + len(made[1].times) + len(made[2].times)
    for headers, raw in [
        ({**h, "Time": "nan"}, img),
        ({**h, "Time": "inf"}, img),
        ({**h, "Time": "-1"}, img),
        ({**h, "Time": "abc"}, img),
        ({"Source": "cam"}, img),  # no clock
        ({"Time": "3"}, img),  # no source
        ({**h, "Time": "3", "Source": ""}, img),
        ({**h, "Time": "3"}, b"not a jpeg"),
        ({**h, "Time": "3"}, b"x" * 512001),
    ]:
        try:
            status, out = call(s, "/frame", raw=raw, headers=headers)
        except (BrokenPipeError, ConnectionResetError):
            assert len(raw) > 512000  # an oversized body is refused unread, so the send may break off
            continue
        assert status in (400, 500) and "error" in out, headers
    assert len(made[0].times) + len(made[1].times) + len(made[2].times) == calls


def test_frame_model_failure_is_reported_not_raised(serve, monkeypatch):
    cv2 = pytest.importorskip("cv2")

    class Broken:
        def __call__(self, frame, t):
            raise cv2.error("boom")

    monkeypatch.setattr(feedback, "Signal", Broken)
    s = serve(SimpleNamespace(key="k", names=["A", "B"], ledger=None))
    status, out = call(s, "/frame", raw=jpeg(), headers={"Source": "c", "Time": "1"})
    assert status == 200 and out == {"error": "Check local video model"}


# ---- /bug and /pose (decoder mocked) ---------------------------------------------------------


@pytest.fixture
def index(tmp_path, monkeypatch):
    from ufc_analyzer.vision import dataset

    path = tmp_path / "index.json"
    path.write_text(
        json.dumps(
            [
                {
                    "fight_id": "f",
                    "path": "v.mp4",
                    "names": ["Red", "Blue"],
                    "sha256": HASH,
                    "live": [[10, 100]],
                    "boxes": [[0, 0, 1, 1]],
                }
            ]
        )
    )
    monkeypatch.setattr(dataset, "INDEX", path)
    return path


def test_bug_route_mocks_the_decoder(serve, index, monkeypatch):
    from ufc_analyzer.vision import broadcast

    seen = []
    bug = SimpleNamespace(seen=True, round=2, clock_left=181.0, names=("Red", "Blue"))
    monkeypatch.setattr(
        broadcast, "read_file_bug", lambda path, t, names: seen.append((path.name, t, names)) or bug
    )
    monkeypatch.setattr(broadcast, "audio_present", lambda path: True)
    s = serve(SimpleNamespace(review=True, key="k", names=["A", "B"]))
    status, out = call(s, "/bug?name=v.mp4&t=12.5")
    assert status == 200 and seen == [("v.mp4", 12.5, ("Red", "Blue"))]
    assert out == {
        "read": True,
        "audio": True,
        "names": ["Red", "Blue"],
        "seen": True,
        "round": 2,
        "clock": 181.0,
        "matched": ["Red", "Blue"],
    }
    monkeypatch.setattr(broadcast, "read_file_bug", lambda *a: None)
    assert call(s, "/bug?name=v.mp4&t=1")[1]["read"] is False
    seen.clear()
    for q in ("name=nope.mp4&t=1", "name=v.mp4&t=-1", "name=v.mp4&t=inf", "name=v.mp4&t=999999", "name=&t=1"):
        status, out = call(s, "/bug?" + q)
        assert status == 200 and out["read"] is False and "why" in out, q
    assert call(s, "/bug?name=v.mp4&t=x")[0] == 400


def test_bug_without_an_index_file(serve, tmp_path, monkeypatch):
    from ufc_analyzer.vision import dataset

    monkeypatch.setattr(dataset, "INDEX", tmp_path / "missing.json")
    s = serve(SimpleNamespace(review=True, key="k", names=["A", "B"]))
    assert call(s, "/bug?name=v.mp4&t=1")[1] == {"read": False, "why": "no stored file for this video"}


def test_pose_route_reads_the_cache_and_never_decodes(serve, index, tmp_path, monkeypatch):
    from ufc_analyzer.vision import pipeline

    np.savez(tmp_path / "pose.npz", size=np.array([640, 360]))
    joints = np.arange(34, dtype=float).reshape(17, 2) + 0.04
    track = SimpleNamespace(
        t=1.5,
        bodies=[
            SimpleNamespace(status="tracked", joints=joints),
            SimpleNamespace(status="lost", joints=None),
        ],
        contact=SimpleNamespace(box=(1.04, 2.0, 3.0, 4.0)),
    )
    quiet = SimpleNamespace(t=2.0, bodies=[], contact=None)
    monkeypatch.setattr(pipeline, "_cache", lambda *a, **k: (tmp_path / "pose.npz", None, [track, quiet]))
    monkeypatch.setattr(pipeline, "_unpack", lambda r: r)
    s = serve(SimpleNamespace(review=True, key="k", names=["A", "B"]))
    status, out = call(s, "/pose?v.mp4")
    assert status == 200 and out["size"] == [640, 360] and out["fight"] == "f"
    assert out["rows"][0]["contact"] == [1.0, 2.0, 3.0, 4.0]
    assert out["rows"][0]["bodies"][0][0] == [0.0, 1.0] and out["rows"][0]["bodies"][1] is None
    assert out["rows"][1] == {"t": 2.0, "bodies": [], "contact": None}
    # no cache for this tracker version, unknown video, broken cache: an empty answer, never a 5xx
    missing = {"rows": [], "missing": "pose not built for this tracker version"}
    assert call(s, "/pose?other.mp4")[1] == missing
    monkeypatch.setattr(pipeline, "_cache", lambda *a, **k: (tmp_path / "pose.npz", None, None))
    assert call(s, "/pose?v.mp4")[1] == missing

    def broken(*a, **k):
        raise OSError("gone")

    monkeypatch.setattr(pipeline, "_cache", broken)
    assert call(s, "/pose?v.mp4")[1] == missing


# ---- ringside mark route and contact labels ---------------------------------------------------


def test_ringside_mark_appends_exact_rows_and_refuses_bad_ones(serve, scratch):
    f = SimpleNamespace(key="K", start=1.0, lock=Lock(), names=["A", "B"], ledger=None)
    s = serve(f)
    path = scratch / "labels" / "ringside_marks.jsonl"
    status, row = call(s, "/ringside/mark", {"video": "v.mp4", "t": 12, "label": "moment", "o": 3})
    assert status == 200
    [saved] = lines(path)
    assert saved == row
    assert (saved["fight"], saved["video"], saved["t"], saved["replay_offset"], saved["label"]) == (
        "K",
        "v.mp4",
        12,
        3,
        "moment",
    )
    assert saved["source"] == "person" and len(saved["id"]) == 32
    assert call(s, "/ringside/mark", {"video": "v.mp4", "t": 13, "label": "finish"})[0] == 200
    assert call(s, "/ringside/mark", {"video": "v.mp4", "t": 13, "label": "undo"})[0] == 200
    before = path.read_bytes()
    for bad in (
        {"video": "../v.mp4", "t": 1, "label": "moment"},
        {"video": "", "t": 1, "label": "moment"},
        {"video": "v.mp4", "t": -1, "label": "moment"},
        {"video": "v.mp4", "t": 86400, "label": "moment"},
        {"video": "v.mp4", "t": True, "label": "moment"},
        {"video": "v.mp4", "t": 1, "label": "bogus"},
        {"video": "v.mp4", "t": 1},
        {"video": 7, "t": 1, "label": "moment"},
    ):
        assert call(s, "/ringside/mark", bad)[0] == 400, bad
    assert path.read_bytes() == before and len(lines(path)) == 3


@pytest.fixture
def contact(serve, scratch):
    entries = [
        {"fight_id": f, "sha256": f * 64, "live": live}
        for f, live in (("a", [[10, 310], [320, 410]]), ("b", [[5, 125]]))
    ]
    plan = feedback.contact_plan(entries)
    s = serve(SimpleNamespace(contact=True, key="contact", names=[], plan=plan, fights={}))
    return s, plan, scratch / "contact.jsonl"


def test_contact_next_save_and_undo_write_exact_rows(contact):
    s, plan, path = contact
    status, nxt = call(s, "/next", {})
    assert status == 200 and nxt["item"]["key"] == plan[0]["key"] and not path.exists()
    status, after = call(
        s, "/save", {"key": plan[0]["key"], "position": "apart", "control": "A", "request_id": rid(1)}
    )
    assert status == 200 and after["item"]["key"] == plan[1]["key"]
    [row] = lines(path)
    assert row["id"] == rid(1) and row["key"] == plan[0]["key"] and row["position"] == "apart"
    assert row["control"] == "none" and row["source"] == "person" and row["blind"] is False
    assert (row["submission"], row["false_alarm"], row["attacker"], row["sub_type"]) == (
        False,
        False,
        None,
        None,
    )
    assert {"fight", "sha256", "t0", "t1", "origin", "window"} <= row.keys()
    sub = {
        "key": plan[1]["key"],
        "position": "ground",
        "control": "B",
        "submission": True,
        "attacker": "B",
        "sub_type": "choke",
        "request_id": rid(2),
    }
    assert call(s, "/save", sub)[0] == 200
    assert call(s, "/save", sub)[0] == 200  # a retry writes nothing new
    rows = lines(path)
    assert len(rows) == 2 and rows[1]["submission"] is True and rows[1]["attacker"] == "B"
    assert rows[1]["sub_type"] == "choke" and rows[1]["control"] == "B"
    status, after = call(s, "/undo", {"request_id": rid(3)})
    assert status == 200 and after["item"]["key"] == plan[1]["key"]
    rows = lines(path)
    assert len(rows) == 3 and rows[2]["undo"] == rid(2) and rows[2]["id"] == rid(3)
    assert [r["id"] for r in feedback.contact_active().values()] == [rid(1)]
    assert call(s, "/undo", {"request_id": rid(3)})[0] == 200 and len(lines(path)) == 3
    assert call(s, "/undo", {"request_id": rid(4)})[0] == 200  # removes the first label
    assert call(s, "/undo", {"request_id": rid(5)})[0] == 400  # nothing left to undo
    assert len(lines(path)) == 4 and not feedback.contact_active()


def test_contact_refuses_bad_labels_and_writes_nothing(contact):
    s, plan, path = contact
    k = plan[0]["key"]
    ok = {"key": k, "position": "clinch", "control": "A", "request_id": rid(1)}
    bad = [
        {"key": "zzz"},
        {"position": "mount"},
        {"control": "C"},
        {"request_id": "short"},
        {"request_id": None},
        {"request_id": "A" * 32},
        {"submission": "yes"},
        {"false_alarm": 1},
        {"attacker": "C"},
        {"sub_type": "wristlock"},
    ]
    for override in bad:
        status, out = call(s, "/save", {**ok, **override})
        assert status == 400 and "error" in out, override
    for body in ({"position": "clinch"}, {"key": k, "control": "A"}):
        assert call(s, "/save", body)[0] == 400
    assert call(s, "/save", raw=b"[]")[0] == 400
    assert call(s, "/undo", {})[0] == 400
    assert call(s, "/undo", {"request_id": rid(9)})[0] == 400  # empty log
    assert call(s, "/nope", {})[0] == 404
    assert not path.exists() or path.read_bytes() == b""
    # a request id cannot be reused for a different label
    assert call(s, "/save", ok)[0] == 200
    assert call(s, "/save", {**ok, "position": "back"})[0] == 400
    assert len(lines(path)) == 1


def test_contact_blind_repeat_waits_for_its_original(contact):
    s, plan, path = contact
    blind = next(w for w in plan if w["blind"])
    original = next(w for w in plan if w["key"] == blind["id"])
    for n, w in enumerate(plan):
        if w is blind:
            break
        assert call(s, "/next", {})[1]["item"]["key"] == w["key"]
        assert (
            call(
                s,
                "/save",
                {"key": w["key"], "position": "clinch", "control": "none", "request_id": rid(n + 1)},
            )[0]
            == 200
        )
    assert call(s, "/next", {})[1]["item"]["key"] == blind["key"]
    assert original["key"] in {r["key"] for r in lines(path)}
    assert set(call(s, "/next", {})[1]["item"]) == {"key", "fight", "t0", "t1"}  # origin never shown


def test_concurrent_contact_saves_never_tear_a_line(contact):
    s, plan, path = contact
    jobs = [(w["key"], 200 + i) for i, w in enumerate(plan[:30])]

    def save(job):
        key, n = job
        return call(s, "/save", {"key": key, "position": "clinch", "control": "A", "request_id": rid(n)})[0]

    with ThreadPoolExecutor(2) as pool:
        assert set(pool.map(save, jobs)) == {200}
    rows = lines(path)
    assert sorted(r["id"] for r in rows) == sorted(rid(n) for _, n in jobs)
    assert len(feedback.contact_active()) == 30


# ---- --label / --contact setup and live_fight -------------------------------------------------


def test_main_label_and_contact_modes_build_their_fight(tmp_path, monkeypatch, capsys):
    built, opened = [], []
    fight = SimpleNamespace(key="f", names=["Red", "Blue"])
    monkeypatch.setattr(screen, "indexed_fight", lambda key, repeat: built.append((key, repeat)) or fight)
    monkeypatch.setattr(screen, "contact_session", lambda: fight)
    monkeypatch.setattr(screen.webbrowser, "open", opened.append)

    class Server:
        server_port = 4321

        def __init__(self, addr, handler):
            pass

        __enter__ = lambda self: self
        __exit__ = lambda self, *a: False

        def serve_forever(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(screen, "Server", Server)
    for argv in (["--label", "f", "--repeat"], ["--label", "f"], ["--contact"]):
        monkeypatch.setattr(screen.sys, "argv", ["ringside", *argv, "--paper-dir", str(tmp_path)])
        screen.main()
    assert built == [("f", True), ("f", False)]
    assert opened == ["http://127.0.0.1:4321"] * 2  # --contact does not open itself
    assert capsys.readouterr().out.count("http://127.0.0.1:4321 Red Blue") == 3

    def unknown(key, repeat):
        raise ValueError("Unknown indexed fight")

    monkeypatch.setattr(screen, "indexed_fight", unknown)
    monkeypatch.setattr(screen.sys, "argv", ["ringside", "--label", "zz"])
    with pytest.raises(SystemExit, match="^2$") as e:
        screen.main()
    assert e.value.code == 2
    assert "error: Unknown indexed fight" in capsys.readouterr().err
    monkeypatch.setattr(screen.sys, "argv", ["ringside", "--contact", "--repeat"])
    with pytest.raises(SystemExit, match="^2$"):
        screen.main()
    assert "error: --repeat requires --label" in capsys.readouterr().err


def test_contact_session_plans_from_the_index_without_pose_caches(tmp_path, monkeypatch):
    from scripts import ufc_windows
    from ufc_analyzer.vision import dataset

    index = tmp_path / "index.json"
    index.write_text(
        json.dumps(
            [
                {
                    "fight_id": "f",
                    "path": "v.mp4",
                    "athlete_ids": ["a", "b"],
                    "sha256": HASH,
                    "start_offset": 1,
                    "source": "s",
                    "license": "s",
                    "date": "2024-01-01",
                    "live": [[10, 310]],
                }
            ]
        )
    )
    (tmp_path / "v.mp4").write_bytes(b"0123")
    monkeypatch.setattr(dataset, "INDEX", index)
    monkeypatch.setattr(feedback, "ROOT", tmp_path)
    monkeypatch.setattr(ufc_windows, "load_tracks", lambda e: None)
    session = screen.contact_session()
    assert session.contact and session.key == "contact" and session.plan
    assert session.fights == {"f": {"path": tmp_path / "v.mp4", "names": ["a", "b"]}}
    assert screen.contact_scores([{"fight_id": "f"}]) == {}


def test_live_fight_from_mocked_espn(monkeypatch):
    bodies = {
        screen.data.ESPN + "600": {"date": "2026-03-07T20:00Z"},
        screen.data.ESPN + "600/competitions/401": {
            "competitors": [{"id": "22"}, {"id": "11"}],
            "description": "3 Rnd (5-5-5)",
        },
        "https://sports.core.api.espn.com/v2/sports/mma/athletes/11": {"displayName": "Alpha Able"},
        "https://sports.core.api.espn.com/v2/sports/mma/athletes/22": {"displayName": "Beta Brown"},
    }
    asked = []
    monkeypatch.setattr(screen, "get", lambda url, timed=False: bodies[url])
    prior = (np.zeros(6), np.zeros(6))
    monkeypatch.setattr(screen.history, "priors", lambda cutoff, a, b: asked.append((cutoff, a, b)) or prior)
    f = screen.live_fight("600/competitions/401")
    assert f.names == ["Alpha Able", "Beta Brown"] and f.ids == ["11", "22"]  # sorted together by name
    assert f.cutoff == "2026-03-06" and asked == [("2026-03-06", "Alpha Able", "Beta Brown")]
    bodies[screen.data.ESPN + "600"]["date"] = "2025-03-07T20:00Z"
    with pytest.raises(ValueError, match="2026"):
        screen.live_fight("600/competitions/401")
    bodies[screen.data.ESPN + "600"]["date"] = "2026-03-07T20:00Z"
    for competitors in ([{"id": "1"}], [{"id": "1"}, {"id": "x"}], [{"id": "1"}] * 3):
        bodies[screen.data.ESPN + "600/competitions/401"]["competitors"] = competitors
        with pytest.raises(ValueError, match="two ESPN"):
            screen.live_fight("600/competitions/401")


def test_mark_route_undoes_by_id_across_two_tabs(serve, scratch):
    s = serve(SimpleNamespace(review=True, key="k", names=["A", "B"]))
    ten = call(s, "/mark", {"video": "v.mp4", "t": 10, "key": "p"})[1]
    twenty = call(s, "/mark", {"video": "v.mp4", "t": 20, "key": "p"})[1]
    assert call(s, "/mark", {"video": "v.mp4", "t": 10, "key": "u", "id": ten["id"]})[0] == 200
    for stale in (ten["id"], "nope"):
        status, out = call(s, "/mark", {"video": "v.mp4", "t": 10, "key": "u", "id": stale})
        assert status >= 400 and "error" in out
    assert [r["id"] for r in feedback.marks("k", "v.mp4")] == [twenty["id"]]
