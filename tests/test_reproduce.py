"""The reproduction record: matches, mismatches and missing inputs on tiny fixtures."""

import json
import subprocess
import sys

import pytest

from scripts import ufc_reproduce as rep


def test_compare_exact_and_tolerance():
    assert rep.compare({"n": 3, "x": 0.1}, {"n": 3, "x": 0.1 + 1e-12})["mismatches"] == 0
    bad = rep.compare({"n": 3, "x": 0.1, "s": "a"}, {"n": 4, "x": 0.2, "s": "a", "extra": 1})
    assert {m["field"] for m in bad["mismatched"]} == {"/n", "/x", "/extra"}


def repo(tmp_path, writer):
    r = tmp_path / "repo"
    (r / "scripts").mkdir(parents=True)
    (r / "scripts" / "__init__.py").write_text("")
    (r / "scripts" / "w.py").write_text(writer)
    for cmd in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", *cmd], cwd=r, check=True)
    (r / "data").mkdir()
    return r


SPEC = {
    "w": {
        "cmd": ["-m", "scripts.w"],
        "saved": "rep.json",
        "fresh": "data/out.json",
        "inputs": ["rep.json", "in.txt"],
        "copied": [],
        "seed": "none",
    }
}
WRITER = "import json; json.dump({'n': 2, 'x': 0.5}, open('data/out.json', 'w'))"


def go(tmp_path, saved, with_input=True, ran_by="Second Person"):
    r = repo(tmp_path, WRITER)
    (r / "data" / "rep.json").write_text(json.dumps(saved))
    if with_input:
        (r / "data" / "in.txt").write_text("x")
    out = rep.reproduce(r, py=sys.executable, specs=SPEC, ran_by=ran_by)
    assert not list((r / ".git" / "worktrees").glob("*"))  # worktree removed
    return out["reports"]["w"], out


def test_match(tmp_path):
    r, out = go(tmp_path, {"n": 2, "x": 0.5})
    assert r["status"] == "match" and out["verdict"] == "pass" and r["ran_by"] == "Second Person"


def test_partial_match_cannot_pass():
    assert rep.verdict({"fight_state": {"status": "match"}}) == "inconclusive"


def test_only_keeps_global_record(tmp_path, monkeypatch):
    monkeypatch.setattr(rep, "REPO", tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    global_record = data / "reproduction.json"
    global_record.write_text("original")
    partial = {"verdict": "inconclusive", "note": "fight_state only"}
    monkeypatch.setattr(rep, "reproduce", lambda **kwargs: partial)
    assert rep.main(["--only", "fight_state"]) == 0
    with pytest.raises(SystemExit, match="2"):
        rep.main(["--only", "fight_state", "--out", str(global_record)])
    assert global_record.read_text() == "original"
    assert json.loads((data / "reproduction.fight_state.json").read_text()) == partial


def test_pass_needs_a_runner_other_than_the_author(tmp_path):
    assert go(tmp_path / "a", {"n": 2, "x": 0.5}, ran_by=None)[1]["verdict"] == "inconclusive"
    assert go(tmp_path / "b", {"n": 2, "x": 0.5}, ran_by="t")[1]["verdict"] == "inconclusive"  # the author


def test_mismatch(tmp_path):
    r, out = go(tmp_path, {"n": 3, "x": 0.5})
    assert r["status"] == "mismatch" and r["mismatched"][0]["field"] == "/n" and out["verdict"] == "fail"


def test_inputs_missing(tmp_path):
    r, out = go(tmp_path, {"n": 2, "x": 0.5}, with_input=False)
    assert r["status"] == "inputs missing" and r["missing"] == ["in.txt"] and out["verdict"] == "inconclusive"
