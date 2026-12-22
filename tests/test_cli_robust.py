"""Exercise the actual script boundaries with private, disposable inputs."""

import os
import runpy
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    Path("scripts").mkdir()
    Path("data/videos").mkdir(parents=True)

    def run(command, code=1):
        name, *args = shlex.split(command)
        script = Path("scripts") / f"ufc_{name}.py"
        shutil.copyfile(ROOT / script, script)
        monkeypatch.setattr(sys, "argv", [str(script), *args])
        with pytest.raises((SystemExit, KeyboardInterrupt)) as stopped:
            runpy.run_path(str(script), run_name="__main__")
        assert isinstance(stopped.value, SystemExit)
        status = stopped.value.code
        err = capsys.readouterr().err
        if isinstance(status, str):
            err += status
            status = 1
        assert status == code, err
        assert len(err.strip().splitlines()) == 1, err
        return err

    return run


@pytest.mark.parametrize("name", ["clip", "train_position", "windows", "danger"])
def test_direct_help(tmp_path, name):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"ufc_{name}.py"), "--help"],
        cwd=tmp_path,
        check=False,
        timeout=30,
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


@pytest.mark.parametrize(
    "command",
    [
        "backtest",
        "predict a b",
        "charts",
        "live --no-fetch",
        "live_eval",
        "danger",
        "fight_state",
        "inplay train-all",
        "context --date 2025-01-01 --a a --b b",
    ],
)
@pytest.mark.parametrize("csv", ["", "wrong\n42\n"])
def test_bad_csv(cli, command, csv):
    for name in (
        "fights",
        "fighters",
        "fight_stats",
        "odds",
        "ufc_fight_results",
        "ufc_event_details",
        "ufc_fight_stats",
    ):
        Path(f"data/{name}.csv").write_text(csv)
    cli(command)


@pytest.mark.parametrize(
    "command",
    [
        "census",
        "containment score folder",
        "clip_demo x 1 2",
        "e2e",
        "dashboard",
        "clip folder video labels",
        "live --no-fetch",
        "live_eval",
        "proof --static",
        "reproduce",
        "fightvision queue",
        "monitor input --context missing",
        "label_status --audit data",
        "windows --index data",
        "train_position --videos data",
    ],
)
def test_unreadable_inputs(cli, command):
    if command.startswith("clip_demo"):
        pytest.importorskip("cv2")
        pytest.importorskip("PIL")
    if command.startswith("monitor"):
        pytest.importorskip("cv2")
    Path("input").touch()
    Path("data/videos/index.json").write_text("{")
    cli(command)


def test_unwritable_report(cli):
    Path("data/fights.csv").write_text("date\n")
    Path("file").touch()
    assert "file" in cli("live_eval --out file/report.json")


def test_interrupted_publish(cli, monkeypatch):
    Path("data/fights.csv").write_text("date\n")
    monkeypatch.setattr(os, "replace", interrupt)
    assert "interrupt" in cli("live_eval", 130).lower()


def interrupt(*args, **kwargs):
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    "command", ["dashboard", "proof --static", "danger", "context --date 2026-03-01 --a Alpha --b BravoA"]
)
def test_interrupted_text_write(cli, monkeypatch, command):
    from tests.test_inplay import raw_cards

    raw_cards(Path("data"))
    results = Path("data/ufc_fight_results.csv")
    results.write_text(results.read_text().replace("Bravo 0", "BravoA"))
    Path("dashboard").mkdir()
    for name in ("index.html", "style.css", "app.js", "proof.html", "proof.css", "proof.js"):
        Path("dashboard", name).touch()
    write = Path.write_text

    def partial(path, text, *args, **kwargs):
        write(path, "partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_text", partial)
    cli(command, 130)
    assert not [p for p in Path("data").rglob("*") if p.is_file() and p.read_bytes() == b"partial"]


@pytest.mark.parametrize("command", ["fetch", "backtest", "charts"])
def test_interrupted_tables(cli, monkeypatch, command):
    import pandas as pd

    from tests.test_live_site import _tables
    from tests.test_mut_data import _patch_net, _upstream

    _patch_net(monkeypatch, _upstream())
    if command != "fetch":
        for name, table in _tables().items():
            table.to_csv(f"data/{name}.csv", index=False)
    if command == "charts":
        figure = pytest.importorskip("matplotlib.figure")
        writer, method = figure.Figure, "savefig"
    else:
        writer, method = pd.DataFrame, "to_csv"

    def partial(self, path, **kwargs):
        Path(path).write_text("partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(writer, method, partial)
    cli(command, 130)
    assert not [p for p in Path(".").rglob("*") if p.is_file() and p.read_bytes() == b"partial"]


@pytest.mark.parametrize(
    "command",
    [
        "fightvision run input --out output.jsonl",
        "vision input --out output.json",
        "monitor input --output output.avi",
    ],
)
def test_interrupted_video(cli, monkeypatch, command):
    from types import SimpleNamespace

    Path("input").touch()
    cap = SimpleNamespace(get=lambda prop: 30, isOpened=lambda: True, read=interrupt, release=lambda: None)

    def writer(path, *args):
        Path(path).write_bytes(b"partial")
        return cap

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            VideoCapture=lambda path: cap,
            CAP_PROP_FPS=1,
            CAP_PROP_FRAME_WIDTH=2,
            CAP_PROP_FRAME_HEIGHT=3,
            VideoWriter=writer,
            VideoWriter_fourcc=lambda *a: 0,
        ),
    )
    cli(command + " --boxes 0 0 10 10 15 0 10 10", 130)
    assert not list(Path(".").glob("output.*"))


def test_interrupted_demo(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    from types import SimpleNamespace

    from scripts import ufc_clip_demo as demo

    monkeypatch.setattr(demo, "OUT", tmp_path)

    def writer(path, *args):
        Path(path).write_bytes(b"partial")
        return SimpleNamespace(isOpened=lambda: True, write=interrupt, release=lambda: None)

    monkeypatch.setattr(demo.cv2, "VideoWriter", writer)
    with pytest.raises(KeyboardInterrupt):
        demo.save([demo.Image.new("RGB", (32, 32))])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("command", ["census", "containment record out", "e2e --fight absent"])
def test_missing_model_or_fight(cli, command):
    from tests.test_script_writes import make_index

    make_index(Path("data/videos"), "abc")
    cli(command)


@pytest.mark.parametrize("command", ["replay_page", "ringside --replay 1/2 --port 0"])
def test_unreadable_archive(cli, command):
    Path("data/archive.sqlite").mkdir()
    cli(command)


@pytest.mark.parametrize(
    "command",
    [
        "vision input --boxes 1 1 8 8 15 1 8 8 --pose absent",
        "monitor input --pose absent --output new.avi --boxes 1 1 8 8 15 1 8 8",
        "clip_demo abc 3 4 --pose absent",
    ],
)
def test_model_path(cli, command):
    import json

    from tests.test_script_writes import make_index

    pytest.importorskip("cv2")
    if command.startswith("clip_demo"):
        pytest.importorskip("PIL")
    Path("input").touch()
    index = make_index(Path("data/videos"), "abc")
    (item,) = json.loads(index.read_text())
    index.write_text(json.dumps([dict(item, names=["A", "B"])]))
    assert "absent" in cli(command)


def test_interrupted_e2e_report(cli, monkeypatch):
    from types import SimpleNamespace

    from tests.test_script_writes import make_index

    make_index(Path("data/videos"), "abc")
    memory = "page size of 4096 bytes\nPages free: 200000\nPages inactive: 0\nPages speculative: 0"
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=memory))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=lambda *a, **kw: None))
    cap = SimpleNamespace(
        get=lambda p: 1, grab=lambda: True, read=lambda: (False, None), release=lambda: None
    )
    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(VideoCapture=lambda p: cap, CAP_PROP_FPS=1, error=RuntimeError)
    )
    interrupted_file(cli, monkeypatch, "e2e --fight abc --out report.json", Path("report.json"))


def test_interrupted_replay(cli, monkeypatch):
    import json
    from contextlib import closing

    from scripts.ufc_replay_page import BOUTS
    from tests.test_inplay import raw_cards
    from ufc_analyzer.inplay_data import db

    raw_cards(Path("data"))
    results = Path("data/ufc_fight_results.csv")
    results.write_text(results.read_text().replace("Bravo 0", "BravoA"))
    plays = [
        {"text": text, "period": {"number": 1}, "wallclock": t}
        for t, text in [(1, "Round Start"), (2, "Fight Over")]
    ]
    with closing(db()) as c, c:
        for key in BOUTS:
            c.execute(
                "insert into fights values(?,?,?,?,?)",
                (key.replace("/", "/competitions/"), "2026-03-01", "Alpha", "BravoA", json.dumps(plays)),
            )
    for name in ("clock_report.json", "inplay_report.json"):
        shutil.copyfile(ROOT / name, name)
    Path("data/pbp_weights.json").write_text('{"cutoff":"2026"}')
    Path("data/pbp_report.json").write_text(
        '{"train_rows":1,"train_fights":1,"submission60":{"holdout":{"brier":0},"constant_brier":0}}'
    )
    Path("data/scenarios.json").write_text('{"KXUFCFIGHT":{"15":{"trades":[],"net":0}}}')
    Path("docs").mkdir()
    interrupted_file(cli, monkeypatch, "replay_page", Path("docs/ringside.html"))


def interrupted_file(cli, monkeypatch, command, path):
    path.write_text("previous")

    def partial(target, *args, **kwargs):
        target.write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_text", partial)
    cli(command, 130)
    assert path.read_text() == "previous"


@pytest.mark.parametrize(
    "command",
    [
        "context --date 2026-01-01 --a Alpha --b Bravo",
        "fightvision cache abc",
        "ringside --replay 1/2 --port 0",
    ],
)
def test_missing_data_is_one_line(cli, command):
    cli(command, 2 if command.startswith("ringside") else 1)


def test_unwritable_video_output(cli):
    Path("file").touch()
    cli("fightvision run input --out file/report.jsonl --boxes 0 0 10 10 15 0 10 10")


def test_wrong_finish_columns(cli):
    Path("data/fights.csv").write_text("method\nSubmission\n")
    cli("danger")


def test_existing_output(cli):
    path = Path("previous.jsonl")
    path.write_text("old")
    err = cli("fightvision run input --out previous.jsonl --boxes 0 0 10 10 15 0 10 10", 2)
    assert "File exists" in err
    assert path.read_text() == "old"


def test_interrupted_live_site(cli, monkeypatch):
    import pandas as pd

    from tests.test_live_site import _tables
    from ufc_analyzer import espn

    for name, table in _tables().items():
        if "date" in table:
            table["date"] += pd.DateOffset(years=1)
        table.to_csv(f"data/{name}.csv", index=False)
    monkeypatch.setattr(espn, "fetch_card", lambda: None)
    Path("site").mkdir()
    interrupted_file(cli, monkeypatch, "live --no-fetch --site site --log picks.csv", Path("site/index.html"))


def test_live_with_one_scored_year(cli, monkeypatch):
    from tests.test_live_site import _tables
    from ufc_analyzer import espn

    for name, table in _tables().items():
        table.to_csv(f"data/{name}.csv", index=False)
    monkeypatch.setattr(espn, "fetch_card", lambda: None)
    assert "year" in cli("live --no-fetch --site site --log picks.csv")
