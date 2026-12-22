"""Browser-code defects found in the web hunt."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "dashboard" / "contact.html"

HARNESS = (
    Path(__file__).with_name("clock.js").read_text()
    + r"""
const els = {}, handlers = {}, store = {};
const stub = () => {
  const el = {hidden: false, textContent: "", children: [], style: {}, dataset: {}, value: "1", attrs: {}, readyState: 4, seeking: false,
    setAttribute(k, v) { this.attrs[k] = v; }, removeAttribute(k) { delete this.attrs[k]; }, getAttribute(k) { return this.attrs[k] ?? null; },
    append() {}, load() {}, pause() {}, play() { return Promise.resolve(); }, addEventListener(e, f) { this.on = {...this.on, [e]: f}; },
    set innerHTML(v) {}, get firstChild() { return stub(); }};
  return el;
};
global.document = {getElementById: id => els[id] ??= stub(), querySelector: () => stub(), createElement: stub,
  addEventListener: (e, f) => { handlers[e] = f; }};
global.window = {addEventListener() {}};
global.sessionStorage = {getItem: k => store[k] ?? null, setItem: (k, v) => { store[k] = v; }, removeItem: k => { delete store[k]; }};
global.AbortSignal = {timeout: () => undefined};
let n = 0; Object.defineProperty(globalThis, "crypto", {value: {randomUUID: () => "id-" + ++n}});
const item = {key: "w1", fight: "f", t0: 0, t1: 3};
const view = {item, upcoming: null, done: 0, total: 5, pace: {today: 0, hour: 0}, progress: null};
const posts = []; let down = new TypeError("Failed to fetch");
global.fetch = async (path, init) => {
  if (path === "/state") return {ok: true, json: async () => ({names: {f: ["Ann", "Bo"]}})};
  if (path === "/undo" || path === "/save") { posts.push(JSON.parse(init.body)); if (down) throw down; }
  return {ok: true, json: async () => view};
};
const press = key => handlers.keydown({key, target: {tagName: "BODY"}, preventDefault() {}, repeat: false});
await (async () => { SCRIPT })();
await sleep(20);
const assert = (c, m) => { if (!c) { console.log("FAIL " + m); process.exit(1); } };
press("u"); await sleep(20);
down = false; els.retry.onclick(); await sleep(20);
assert(posts.length === 2 && posts[0].request_id === posts[1].request_id, "undo retry reuses its request id");
els.clip.on.loadedmetadata(); els.clip.on.seeked(); await sleep(600);
down = new DOMException("Timed out", "TimeoutError"); await els.undo.onclick();
down = false; press("a"); await els.enter.onclick();
assert(els.save.textContent === "Saved", "intervening save succeeded");
await els.undo.onclick();
assert(posts.length === 5 && posts[2].request_id !== posts[4].request_id, "undo after save needs a new request id");
console.log("ok");
"""
)


@pytest.mark.skipif(not shutil.which("node"), reason="node missing")
def test_undo_retry_reuses_request_id():
    script = re.search(r'<script type="module">\n(.*)</script>', PAGE.read_text(), re.DOTALL).group(1)
    out = subprocess.run(
        ["node", "--input-type=module", "-e", HARNESS.replace("SCRIPT", script)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert out.stdout.strip() == "ok", out.stdout + out.stderr


def test_double_buy_press_posts_once():
    import shutil
    import subprocess
    from pathlib import Path

    import pytest

    if not shutil.which("node"):
        pytest.skip("node missing")
    src = (Path(__file__).resolve().parents[1] / "dashboard" / "ringside.js").read_text()
    logic = src[src.index("let paperBusy") : src.index("async function sellAll(")]
    script = (
        "let offset=0,d={value:[{side:'a'}],paper:null};const said=[],posts=[];"
        "const say=m=>{said.push(m);return m;},renderPaper=()=>{};"
        "globalThis.fetch=async(p)=>{posts.push(p);await new Promise(r=>setTimeout(r,20));"
        "return{json:async()=>({positions:[]})};};"
        + logic
        + "(async()=>{await Promise.all([buy('value'),buy('value')]);await buy('value');"
        "console.log(JSON.stringify(posts));})();"
    )
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
    assert (
        out.strip() == '["/paper/buy","/paper/buy"]'
    )  # two presses at once -> one post, a later press -> one more
