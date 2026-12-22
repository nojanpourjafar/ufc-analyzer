"""contact.html failure path: a failed save keeps the pending label, says so, and retries the same request."""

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
const posts = []; let down = true;
global.fetch = async (path, init) => {
  if (path === "/state") return {ok: true, json: async () => ({names: {f: ["Ann", "Bo"]}})};
  if (path === "/save") { posts.push(JSON.parse(init.body)); if (down) throw new TypeError("Failed to fetch"); }
  return {ok: true, json: async () => view};
};
const press = key => handlers.keydown({key, target: {tagName: "BODY"}, preventDefault() {}, repeat: false});
await (async () => { SCRIPT })();
await sleep(20);
const clip = els.clip;
clip.on.loadedmetadata(); clip.on.seeked();
await sleep(600);
press("a"); press("Enter"); await sleep(20);
const assert = (c, m) => { if (!c) { console.log("FAIL " + m); process.exit(1); } };
assert(!els.alert.hidden && /Your label is kept/.test(els.why.textContent), "alert shown");
assert(/cannot reach the server/.test(els.why.textContent), "reason plain");
assert(JSON.parse(store.draft).choice.position === "apart", "draft kept");
down = false; els.retry.onclick(); await sleep(20);
assert(els.alert.hidden, "alert cleared");
assert(posts.length === 2 && posts[0].request_id === posts[1].request_id && posts[1].position === "apart", "same request retried");
console.log("ok");
"""
)


@pytest.mark.skipif(not shutil.which("node"), reason="node missing")
def test_failed_save_keeps_label_shows_alert_and_retries_same_request():
    script = re.search(r'<script type="module">\n(.*)</script>', PAGE.read_text(), re.DOTALL).group(1)
    code = HARNESS.replace("SCRIPT", script)
    out = subprocess.run(
        ["node", "--input-type=module", "-e", code], check=False, capture_output=True, text=True, timeout=30
    )
    assert out.stdout.strip() == "ok", out.stdout + out.stderr
