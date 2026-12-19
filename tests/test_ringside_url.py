"""The Ringside moment parser (#t=R1-2:30 or #t=150) rejects anything else."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SRC = (Path(__file__).resolve().parents[1] / "dashboard" / "ringside.js").read_text()
CASES = {
    "#t=R1-2:30": 150,
    "#t=r3-0:00": 900,
    "#t=R5-5:00": 1200,
    "#t=150": 150,
    "#t=12.5": 12.5,
    "#t=R1-5:01": None,
    "#t=R6-1:00": None,
    "#t=R1-2:75": None,
    "#t=-5": None,
    "#t=abc": None,
    "#t=": None,
    "": None,
}


@pytest.mark.skipif(not shutil.which("node"), reason="node missing")
def test_parse_moment():
    fn = re.search(r"function parseMoment.*?\n}\n", SRC, re.DOTALL).group(0)
    script = fn + f"console.log(JSON.stringify({list(CASES)!r}.map(parseMoment)))"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == list(CASES.values())


@pytest.mark.skipif(not shutil.which("node"), reason="node missing")
def test_hash_beyond_the_replay_or_in_a_missing_round_is_ignored():
    fn = re.search(r"function inReplay.*?\n}\n", SRC, re.DOTALL).group(0)
    script = (
        "const line=[{n:1,s:0},{n:1,s:290},{n:2,s:400}];let location={hash:''};"
        + fn
        + "const ok=(h,s)=>{location.hash=h;return inReplay(s)};"
        + "console.log(JSON.stringify([ok('#t=150',150),ok('#t=400',400),ok('#t=401',401),"
        + "ok('#t=R5-0:00',1500),ok('#t=R3-4:00',1100),ok('#t=R2-4:00',360)]))"
    )
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [True, True, False, False, False, True]
