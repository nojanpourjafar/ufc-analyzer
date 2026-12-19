"""Ringside undo logic, run in node with a fake server."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SRC = (Path(__file__).resolve().parents[1] / "dashboard" / "ringside.js").read_text()
LOGIC = SRC[SRC.index("function fighterOf") : SRC.index("let undoing")]
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node missing")


def run(body):
    """Run a scenario; `server` records posts and applies each to a fake label list."""
    script = (
        LOGIC
        + """
const posts=[];let labels=[],fail=null;
const post=async(market,b)=>{
  posts.push({market,...b});
  if(fail==="throw")throw new Error("down");
  if(fail)return{error:fail};
  if(b.key==="u"||b.label==="undo")labels=labels.filter(x=>x.video!==b.video||x!==labels.filter(y=>y.video===b.video).at(-1));
  else if(b.key==="a"||b.key==="b")labels.filter(x=>x.video===b.video).at(-1).fighter=b.key.toUpperCase();
  return{};
};
const entry=(o)=>({text:"",market:false,o:0,saved:true,video:"A.mp4",fight:"s",t:5,edit:false,...o});
const out={};
(async()=>{"""
        + body
        + """
console.log(JSON.stringify({out,posts,labels}));})();"""
    )
    r = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_undo_posts_against_the_saved_video():
    r = run(
        """
const stack=[entry({video:"A.mp4",t:7})];
labels=[{video:"A.mp4"},{video:"B.mp4"}];
out.msg=await undoTop(stack,post,"s");
out.left=stack.length;"""
    )
    assert r["posts"] == [{"market": False, "key": "u", "t": 7, "video": "A.mp4"}]
    assert r["labels"] == [{"video": "B.mp4"}]
    assert r["out"]["left"] == 0


def test_fighter_edit_restores_previous_and_keeps_label():
    r = run(
        """
const stack=[entry({t:1})];
labels=[{video:"A.mp4",fighter:null}];
stack.push(entry({t:1,edit:true,key:"a",prev:fighterOf(stack,"A.mp4")}));
labels[0].fighter="A";
stack.push(entry({t:1,edit:true,key:"b",prev:fighterOf(stack,"A.mp4")}));
labels[0].fighter="B";
out.prev=stack.at(-1).prev;
out.m1=await undoTop(stack,post,"s");
out.f1=labels[0].fighter;
out.m2=await undoTop(stack,post,"s");
out.f2=labels[0].fighter;
out.left=stack.length;"""
    )
    assert r["out"]["prev"] == "a"
    assert r["out"]["f1"] == "A"
    # first fighter edit had no fighter before: nothing to restore, label stays
    assert r["out"]["f2"] == "A" and len(r["labels"]) == 1
    assert r["out"]["left"] == 1
    assert [p["key"] for p in r["posts"]] == ["a"]


@pytest.mark.parametrize("fail", ["throw", "mark a moment first"])
def test_failed_undo_keeps_the_entry(fail):
    r = run(
        f"""
const stack=[entry()];fail={fail!r};
out.msg=await undoTop(stack,post,"s");
out.left=stack.length;"""
    )
    assert r["out"]["left"] == 1
    assert "Undo failed" in r["out"]["msg"]
