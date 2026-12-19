"""Ringside undo logic, run in node with a fake server."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SRC = (Path(__file__).resolve().parents[1] / "dashboard" / "ringside.js").read_text()
LOGIC = SRC[SRC.index("const clipReady") : SRC.index("async function queue(")]
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node missing")


def run(body):
    """Run a scenario; `server` records posts and applies each to a fake label list."""
    script = (
        LOGIC
        + """
const out={};
let readyAt=-1e9,video={seeking:false,readyState:4,currentTime:0},name="A.mp4",offset=0,d=null,session="s";
const say=m=>{out.said=m;return m;},renderMarks=()=>{},mmss=x=>String(x),marks=[];
const posts=[];let labels=[],fail=null,n=0;
const find=b=>labels.find(x=>x.id===b.id);
const post=async(market,b)=>{
  posts.push({market,...b});
  if(fail==="throw")throw new Error("down");
  if(fail)return{error:fail};
  if(b.key==="u")labels=labels.filter(x=>x.id!==b.id);
  else if(find(b)){const x=find(b),prev=x.fighter;x.fighter=b.key==="n"?null:b.key.toUpperCase();return{...x,prev};}
  return{};
};
const entry=(o)=>({id:"L",text:"",market:false,o:0,saved:true,video:"A.mp4",fight:"s",t:5,edit:false,rev:0,...o});
(async()=>{"""
        + body
        + """
console.log(JSON.stringify({out,posts,labels}));})();"""
    )
    r = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_undo_posts_the_saved_id_against_the_saved_video():
    r = run(
        """
const stack=[entry({id:"x",video:"A.mp4",t:7})];
labels=[{id:"x",video:"A.mp4"},{id:"y",video:"A.mp4"}];
out.msg=await undoTop(stack,post,"s");
out.left=stack.length;"""
    )
    assert r["posts"] == [{"market": False, "key": "u", "id": "x", "expect": 0, "t": 7, "video": "A.mp4"}]
    assert r["labels"] == [{"id": "y", "video": "A.mp4"}]
    assert r["out"]["left"] == 0


def test_market_undo_names_its_mark():
    r = run(
        """
const stack=[entry({id:"m1",market:true,o:40})];
await undoTop(stack,post,"s");"""
    )
    assert r["posts"] == [{"market": True, "label": "undo", "undo": "m1", "o": 40, "t": 5, "video": "A.mp4"}]


def test_fighter_edits_restore_exactly_including_unset():
    r = run(
        """
labels=[{id:"L",video:"A.mp4",fighter:null}];
const stack=[entry({})];
// U, 1, (a market mark in between), 2, then two undos
stack.push(entry({edit:true,key:"a",prev:null}));
stack.push(entry({market:true,id:"M"}));
stack.push(entry({edit:true,key:"b",prev:"A"}));
labels[0].fighter="B";
await undoTop(stack,post,"s");
out.f1=labels[0].fighter;
await undoTop(stack,post,"s");
await undoTop(stack,post,"s");
out.f2=labels[0].fighter;
out.left=stack.length;"""
    )
    assert r["out"]["f1"] == "A"
    assert r["out"]["f2"] is None
    assert [p.get("key") for p in r["posts"]] == ["a", None, "n"]
    assert r["out"]["left"] == 1


def test_save_finishing_during_an_undo_keeps_its_stack_entry():
    r = run(
        """
const stack=[entry({id:"old"})];
labels=[{id:"old",video:"A.mp4"}];
let release;const gate=new Promise(res=>release=res);
const slow=async(m,b)=>{await gate;return post(m,b);};
const undo=inOrder(()=>undoTop(stack,slow,"s"));
const saved=inOrder(async()=>{stack.push(entry({id:"new"}));});
release();await undo;await saved;
out.ids=stack.map(e=>e.id);"""
    )
    assert r["out"]["ids"] == ["new"]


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


def test_capture_at_keypress_survives_a_queued_video_switch():
    r = run(
        """
let release;const gate=new Promise(res=>release=res);
global.fetch=async(u,o)=>{const b=JSON.parse(o.body);posts.push(b);if(posts.length===1)await gate;return{json:async()=>({id:"i"+posts.length})};};
video.currentTime=1;const first=save("p","one");
video.currentTime=10;offset=77;const second=save("p","two");
name="B.mp4";video.currentTime=40;video.readyState=0;offset=5;
release();await first;await second;
out.m=marks.length;"""
    )
    assert [(p["video"], p["t"]) for p in r["posts"]] == [("A.mp4", 1), ("A.mp4", 10)]


def test_fighter_edit_names_this_tabs_label_and_undo_expects_its_revision():
    r = run(
        """
let n=0;global.fetch=async(u,o)=>{const b=JSON.parse(o.body);posts.push(b);n++;return{json:async()=>b.key==="p"?{id:"mine",rev:0}:{id:b.id,prev:null,rev:b.expect===undefined?1:b.expect+1}};};
await save("p","mark");
await save("a","edit");
await undoTop(marks,(m,b)=>fetch("/mark",{method:"POST",body:JSON.stringify(b)}).then(r=>r.json()),"s");"""
    )
    assert [(p["key"], p.get("id"), p.get("expect")) for p in r["posts"]] == [
        ("p", None, None),
        ("a", "mine", None),
        ("n", "mine", 1),
    ]
