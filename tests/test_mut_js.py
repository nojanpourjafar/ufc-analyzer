"""Node-driven checks on the browser code: the ringside page, the label tool and the static site scripts."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from ufc_analyzer import site

ROOT = Path(__file__).resolve().parents[1]
RINGSIDE = ROOT / "dashboard" / "ringside.js"
CONTACT = ROOT / "dashboard" / "contact.html"

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node missing")


def node(script, module=False):
    cmd = ["node", "--input-type=module", "-e", script] if module else ["node", "-e", script]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout


def between(src, start, end):
    return src[src.index(start) : src.index(end)]


# ------------------------------------------------------------------ a fake page for the real scripts

DOM = (
    Path(__file__).with_name("clock.js").read_text()
    + r"""
const els = {}, doc = {}, calls = [];
const ctx = new Proxy({}, {get: () => () => ({width: 0})});
const mk = (tag = "div") => ({tagName: tag.toUpperCase(), textContent: "", hidden: false, style: {}, dataset: {}, children: [],
  attrs: {}, className: "", value: "1", readyState: 4, seeking: false, paused: true, currentTime: 0, clientWidth: 0, clientHeight: 0,
  classList: {add() {}, remove() {}}, L: {},
  setAttribute(k, v) { this.attrs[k] = String(v); }, removeAttribute(k) { delete this.attrs[k]; }, getAttribute(k) { return this.attrs[k] ?? null; },
  append(...c) { this.children.push(...c); }, replaceChildren(...c) { this.children = c; }, addEventListener(e, f) { this.L[e] = f; },
  matches: () => false, focus() {}, load() {}, pause() {}, play() { return Promise.resolve(); }, getContext: () => ctx,
  getBoundingClientRect: () => ({left: 0, width: 100}), set innerHTML(v) { this.children = []; }, get firstChild() { return this._fc ??= mk(); }});
global.document = {getElementById: id => els[id] ??= mk(), querySelector: () => els.__out ??= mk(), querySelectorAll: () => [],
  createElement: mk, addEventListener(e, f) { doc[e] = f; }, body: mk()};
global.window = {addEventListener() {}};
const store = {};
global.sessionStorage = {getItem: k => store[k] ?? null, setItem: (k, v) => { store[k] = String(v); }, removeItem: k => { delete store[k]; }};
global.addEventListener = () => {};
global.history = {replaceState() {}};
global.location = {hash: ""};
global.getComputedStyle = () => ({getPropertyValue: () => ""});
global.setInterval = () => 0;
URL.createObjectURL = () => "blob:x"; URL.revokeObjectURL = () => {};
const press = key => doc.keydown({key, target: {tagName: "BODY"}, preventDefault() {}, repeat: false});
const fail = m => { console.log("FAIL " + m); process.exit(1); };
const eq = (a, b, m) => { if (JSON.stringify(a) !== JSON.stringify(b)) fail(m + ": got " + JSON.stringify(a) + " want " + JSON.stringify(b)); };
global.fetch = async (path, init) => {
  const body = init?.body && typeof init.body === "string" ? JSON.parse(init.body) : undefined;
  calls.push({path, body});
  const out = await route(path, body);
  return {ok: out.__status ? out.__status < 400 : true, json: async () => out};
};
"""
)

RINGSIDE_ENV = r"""
const vm = require("node:vm"), fs = require("node:fs");
const names = ["Ann", "Bo"];
const state = (extra = {}) => ({names, replay: true, review: false, n: 2, total: 3, seconds: 400, phase: "Active", day: "Sat", fight: "f1",
  duration: 600, through: 1, history: ["1", "2"], p: {a: .62, b: .38, a_sub: .1, b_sub: .2, a_ko: .3, b_ko: .25, a_decision: .6, b_decision: .55},
  stats: [[0, 5, 0, 2, 0, 1, 30], [0, 7, 0, 1, 0, 0, 12]], risk: {submission60: .05, finish60: .12, submission: .3}, mass: {1: .1},
  ages: {}, errors: {}, latency: {}, vision: {available: false}, market: {}, value: [], likely: [], paper: null, ...extra});
let current = state(), timeline = {points: [], events: []};
const route = async (path, body) => {
  if (path === "/timeline") return timeline;
  if (path.startsWith("/state")) return current;
  if (path.startsWith("/pose")) return {rows: []};
  if (typeof extraRoute === "function") return extraRoute(path, body);
  return {};
};
globalThis.extraRoute = null;
vm.runInThisContext(fs.readFileSync(process.env.RS_PATH || "RSPATH", "utf8"), {filename: "ringside.js"});
const get = code => vm.runInThisContext(code);
await_boot = null;
"""

CONTACT_ENV = r"""
const items = [1, 2, 3, 4, 5, 6, 7].map(i => ({key: "w" + i, fight: "f", t0: 0, t1: 3}));
let at = 0, delay = 0, down = null;
const view = () => ({item: items[at] || null, upcoming: null, done: at, total: 7, pace: {today: at, hour: at}, progress: null});
const route = async (path, body) => {
  if (path === "/state") return {names: {f: ["Ann", "Bo"]}};
  if (path === "/next") return view();
  if (path === "/save" || path === "/undo") {
    await (delay ? new Promise(resolve => setTimeout(resolve, delay)) : flush());
    if (down) throw down;
    if (path === "/save") at++; else at = Math.max(0, at - 1);
    return view();
  }
  return {};
};
let n = 0; Object.defineProperty(globalThis, "crypto", {value: {randomUUID: () => "id-" + ++n}});
const saves = () => calls.filter(c => c.path === "/save").map(c => c.body);
const undos = () => calls.filter(c => c.path === "/undo").map(c => c.body);
const ready = async () => { els.clip.L.loadedmetadata?.(); els.clip.L.seeked?.(); await sleep(560); };
"""


def run_ringside(scenario):
    script = (
        DOM
        + RINGSIDE_ENV.replace("RSPATH", str(RINGSIDE))
        + "(async () => {await sleep(30);"
        + scenario
        + "\nconsole.log('ok'); process.exit(0);})();"
    )
    assert node(script).strip() == "ok"


def contact_script():
    return re.search(r'<script type="module">\n(.*)</script>', CONTACT.read_text(), re.DOTALL).group(1)


def run_contact_module(scenario):
    script = (
        DOM + CONTACT_ENV + "await (async () => {" + contact_script() + "})();\nawait sleep(20);\n" + scenario
    )
    out = node(script + "\nconsole.log('ok'); process.exit(0);", module=True)
    assert out.strip() == "ok", out


# ------------------------------------------------------------------ ringside: pure formatters and maths


def test_ringside_formatters():
    src = RINGSIDE.read_text()
    logic = between(src, "const pct", "const KIND")
    script = (
        logic
        + r"""
const out = [pct(.1234), pct(null), pct(.5), pct(1), cents(.456), cents(null), cents(.5), signed(2.34, ""), signed(-2.34, ""),
  signed(0, ""), signed(3.6, "¢"), signed(-0.4, "¢"), signed(null, "¢"), signed(2.25, " pp"), mmss(65), mmss(300), mmss(59.9), mmss(0), mmss(3599),
  money(-1.5), money(0), money(2), money(0.005), money(1234.5)];
console.log(JSON.stringify(out));"""
    )
    got = json.loads(node(script))
    assert got == ["12.3%", "—", "50.0%", "100.0%", "46¢", "—", "50¢", "+2.3", "−2.3", "0.0", "+4¢", "−0¢", "—", "+2.3 pp",
                   "1:05", "5:00", "0:59", "0:00", "59:59", "−$1.50", "$0.00", "$2.00", "$0.01", "$1234.50"]  # fmt: skip


def test_ringside_momentum_is_change_over_sixty_active_seconds():
    src = RINGSIDE.read_text()
    script = (
        between(src, "function mom(", "function points(")
        + r"""
const pts = [{s: 0, p: .5}, {s: 10, p: .52}, {s: 20, p: .53}, {s: 70, p: .7}, {s: 80, p: .9}];
const r = i => { const v = mom(pts, i); return v == null ? null : Math.round(v * 1000) / 1000; };
console.log(JSON.stringify([r(0), r(2), r(3), r(4)]));"""
    )
    # 70 s looks back to the nearest point at or before 10 s; 80 s to the one at 20 s; the first sixty seconds have no value
    assert json.loads(node(script)) == [None, None, 0.18, 0.37]


def test_ringside_moment_links_and_warp():
    src = RINGSIDE.read_text()
    script = (
        r"let line = [{o: 0, s: 0}, {o: 10, s: 100}, {o: 20, s: 200}];"
        + between(src, "function parseMoment", "function syncHash")
        + r"""
const mmss = s => s;
console.log(JSON.stringify([parseMoment("#t=R1-2:30"), parseMoment("#t=R2-5:00"), parseMoment("#t=R1-5:01"), parseMoment("#t=R1-2:60"),
  parseMoment("#t=150"), parseMoment("#t=150.5"), parseMoment("#t=R6-1:00"), parseMoment("#t=R1-0:00"), parseMoment("#t=x"), parseMoment(""),
  parseMoment("#t=R0-1:00"), warp("o", "s", 5), warp("s", "o", 150), warp("o", "s", -1), warp("o", "s", 99), warp("o", "s", 10)]));"""
    )
    assert json.loads(node(script)) == [
        150,
        300,
        None,
        None,
        150,
        150.5,
        None,
        300,
        None,
        None,
        None,
        50,
        15,
        0,
        200,
        100,
    ]


# ------------------------------------------------------------------ ringside: undo and paper ledger


UNDO = r"""
const mmss = s => s;
let sent = [], reply = {rev: 7}, fails = false;
const post = async (market, body) => { sent.push([market, body]); if (fails) throw Error("x"); return reply; };
const mark = o => ({saved: true, fight: "S", id: "i1", rev: 3, t: 12.5, video: "v.mp4", o: 40, market: false, edit: false, ...o});
"""


def test_undo_top_sends_the_right_target_for_each_kind_of_mark():
    src = RINGSIDE.read_text()
    script = (
        UNDO
        + between(src, "async function undoTop", "function save(")
        + r"""
(async () => {
  const out = [];
  let stack = [mark({id: "a"}), mark({id: "b", rev: 4})];
  out.push(await undoTop(stack, post, "S"), stack.length);
  stack = [mark({id: "m", market: true})];
  out.push(await undoTop(stack, post, "S"));
  stack = [mark({id: "e", edit: true, prev: "A", rev: 5})];
  out.push(await undoTop(stack, post, "S"));
  stack = [mark({id: "e", edit: true, prev: null, rev: 6})];
  out.push(await undoTop(stack, post, "S"));
  const base = mark({id: "p", rev: 2}), edit = mark({id: "p", edit: true, prev: "B", rev: 9});
  const other = mark({id: "q", rev: 1});
  stack = [base, other, edit]; reply = {rev: 11};
  await undoTop(stack, post, "S");
  out.push(base.rev, other.rev, stack.length);
  console.log(JSON.stringify([sent, out]));
})();"""
    )
    sent, out = json.loads(node(script))
    assert sent[0] == [False, {"key": "u", "id": "b", "expect": 4, "t": 12.5, "video": "v.mp4"}]
    assert sent[1] == [True, {"label": "undo", "undo": "m", "o": 40, "t": 12.5, "video": "v.mp4"}]
    assert sent[2] == [False, {"key": "a", "id": "e", "expect": 5, "t": 12.5, "video": "v.mp4"}]
    assert sent[3] == [False, {"key": "n", "id": "e", "expect": 6, "t": 12.5, "video": "v.mp4"}]
    assert sent[4][1]["key"] == "b" and sent[4][1]["expect"] == 9
    assert out == ["Last mark removed", 1, "Last mark removed", "Fighter edit undone · restored A",
                   "Fighter edit undone · fighter cleared", 11, 1, 2]  # fmt: skip


def test_undo_top_keeps_the_entry_when_it_cannot_be_undone():
    src = RINGSIDE.read_text()
    script = (
        UNDO
        + between(src, "async function undoTop", "function save(")
        + r"""
(async () => {
  const out = [];
  let stack = [];
  out.push(await undoTop(stack, post, "S"));
  stack = [mark({fight: "other"})]; out.push(await undoTop(stack, post, "S"), stack.length);
  stack = [mark({id: null})]; out.push(await undoTop(stack, post, "S"), stack.length);
  reply = {error: "row changed"}; stack = [mark()]; out.push(await undoTop(stack, post, "S"), stack.length);
  reply = {}; fails = true; stack = [mark()]; out.push(await undoTop(stack, post, "S"), stack.length);
  stack = [{saved: false, text: "x"}]; fails = false; sent = [];
  out.push(await undoTop(stack, post, "S"), stack.length, sent.length);
  console.log(JSON.stringify(out));
})();"""
    )
    assert json.loads(node(script)) == [
        "No new marks",
        "Undo failed · this mark belongs to another session, entry kept", 1,
        "Undo failed · this mark has no id, entry kept", 1,
        "Undo failed · row changed · entry kept", 1,
        "Undo failed · could not reach local labels, entry kept", 1,
        "Last mark removed", 0, 0,
    ]  # fmt: skip


PAPER = r"""
let offset = 12.9, d = {review: false, names: ["Ann", "Bo"], value: [{side: "b", p: .5}, {side: "a", p: .4}], likely: [{side: "a"}], paper: {positions: [{qty: 1}]}};
const said = [], sent = []; let reply = {positions: [], a: 1}, release = null, rendered = 0;
const say = m => { said.push(m); }, renderPaper = () => { rendered++; };
globalThis.fetch = async (p, init) => { sent.push([p, JSON.parse(init.body)]); if (release) await release; if (reply === "down") throw TypeError("x"); return {json: async () => reply}; };
"""


def test_paper_orders_use_the_picked_row_and_the_replay_offset():
    src = RINGSIDE.read_text()
    script = (
        PAPER
        + between(src, "let paperBusy", "function clockText(")
        + r"""
(async () => {
  await buy("value"); await buy("likely");
  d.value = []; await buy("value");
  d.review = true; await buy("likely"); d.review = false;
  d.paper = {positions: [{qty: 1}]}; await sellAll();
  d.paper = {positions: []}; await sellAll();
  console.log(JSON.stringify([sent, said]));
})();"""
    )
    sent, said = json.loads(node(script))
    assert sent == [
        ["/paper/buy", {"side": "b", "list": "value", "qty": 10, "o": 12}],
        ["/paper/buy", {"side": "a", "list": "likely", "qty": 10, "o": 12}],
        ["/paper/sellall", {"o": 12}],
    ]  # fmt: skip
    assert said == ["Paper buy filled at the ask", "Paper buy filled at the ask", "No pick clears the 5-point edge right now",
                    "Paper positions closed at the bid", "No open paper positions"]  # fmt: skip


def test_paper_failure_keeps_the_ledger_and_frees_the_next_press():
    src = RINGSIDE.read_text()
    script = (
        PAPER
        + between(src, "let paperBusy", "function clockText(")
        + r"""
(async () => {
  const before = d.paper;
  reply = {error: "market closed"}; await buy("value");
  const afterError = d.paper === before, said1 = said.at(-1);
  reply = "down"; await buy("value");
  const afterDown = d.paper === before, said2 = said.at(-1);
  reply = {positions: [], fees: 0}; await buy("value");
  console.log(JSON.stringify([afterError, said1, afterDown, said2, sent.length, d.paper !== before, rendered]));
})();"""
    )
    assert json.loads(node(script)) == [
        True,
        "market closed",
        True,
        "Could not reach the paper ledger",
        3,
        True,
        1,
    ]


def test_paper_second_press_is_dropped_while_the_first_is_pending():
    src = RINGSIDE.read_text()
    script = (
        PAPER
        + between(src, "let paperBusy", "function clockText(")
        + r"""
(async () => {
  let go; release = new Promise(r => { go = r; });
  const first = buy("value"), second = buy("likely");
  await second; go(); await first; release = null;
  await buy("likely");
  console.log(JSON.stringify(sent.map(s => s[1].list)));
})();"""
    )
    assert json.loads(node(script)) == ["value", "likely"]


# ------------------------------------------------------------------ ringside: the rendered page


def test_ringside_shows_each_number_for_its_own_fighter():
    run_ringside(r"""
  timeline = {points: [{o: 0, s: 0, n: 1, p: .5, mid: null, buy: null}, {o: 60, s: 60, n: 1, p: .56, mid: null, buy: null}], events: []};
  current = state({outcome: {winner: "b", method: "ko"}, phase: "Ended",
    market: {a: {mid: .6, bid: .58, ask: .62, change60: .03}, b: {mid: .4, bid: .38, ask: .42, change60: -.03}},
    value: [{side: "b", p: .55, ask: .4, fee: .02, edge: .08, age: 3}, {side: "a", p: .51, ask: .5, fee: .01, edge: .05, age: 1},
            {side: "a", p: .5, ask: .5, fee: .01, edge: .03, age: 2}, {side: "b", p: .4, ask: .5, fee: .01, edge: -.01, age: 9},
            {side: "a", p: .5, ask: .5, fee: .01, edge: 0, age: 4}],
    likely: []});
  get("offset = 60; timelineRetry = 0");
  await get("update()");
  eq(els.pa.textContent, "62.0%", "pa"); eq(els.pb.textContent, "38.0%", "pb");
  eq(els.split.style.width, "62%", "split");
  eq(els.splitbar.attrs["aria-label"], "Win split 62.0% to 38.0%", "aria");
  eq(els.ma.textContent, "+6.0 pp / 60s", "momentum A"); eq(els.mb.textContent, "−6.0 pp / 60s", "momentum B");
  eq([Math.round(parseFloat(els.mba.style.width)), els.mba.style.left], [18, "50%"], "bar A");
  eq([parseFloat(els.mbb.style.width), parseFloat(els.mbb.style.left)].map(Math.round), [18, 32], "bar B");
  eq(els.clock.textContent, "Ended", "clock shows phase when not active");
  eq(els.round.textContent, "Ann vs Bo · Sat · Replay clock · Round 2 of 3 · Result: Bo won by KO/TKO", "round");
  eq(els.value.children.map(li => li.textContent), [
    "Bo win · 55.0% model · 40¢ ask · 2¢ fee · +8.0 pts net · 3s old · clears 5-point threshold",
    "Ann win · 51.0% model · 50¢ ask · 1¢ fee · +5.0 pts net · 1s old · clears 5-point threshold",
    "Ann win · 50.0% model · 50¢ ask · 1¢ fee · +3.0 pts net · 2s old · thin margin",
    "Bo win · 40.0% model · 50¢ ask · 1¢ fee · −1.0 pts net · 9s old · overpriced",
    "Ann win · 50.0% model · 50¢ ask · 1¢ fee · 0.0 pts net · 4s old · thin margin"], "value list");
  eq(els.likely.children.map(li => li.textContent), ["No pick · below minimum net margin"], "empty list");
  const rows = els.kalshi.children.map(tr => tr.children.map(c => c.textContent).slice(0, 4));
  eq(rows, [["Ann", "60¢", "58 / 62¢", "+3¢"], ["Bo", "40¢", "38 / 42¢", "−3¢"]], "market rows");
  eq(els.stats.children.slice(0, 4).map(tr => tr.children.map(c => String(c.textContent))),
    [["5", "Sig. strikes", "7"], ["2", "Takedowns", "1"], ["30", "Control (s)", "12"], ["1", "Sub attempts", "0"]], "stat rows");
  eq(els.stats.children.slice(4).map(tr => tr.children.map(c => String(c.textContent))),
    [["10.0%", "Win by submission", "20.0%"], ["30.0%", "Win by KO/TKO", "25.0%"], ["60.0%", "Win by decision", "55.0%"]], "method rows");
  eq(els.risk.textContent, "Events model · submission in 60s 5.0% · any finish in 60s 12.0% · submission by end 30.0% · round finish R1 10.0%", "risk");
  eq(els.sub0.textContent, "Ann —", "sub0");
""")


def test_ringside_clock_counts_down_and_live_momentum_waits_for_sixty_seconds():
    run_ringside(r"""
  current = state({replay: false, seconds: 100, n: 1, phase: "Active"});
  await get("update()");
  eq(els.clock.textContent, "3:20", "countdown");
  eq(els.ma.textContent, "waiting for 60 s of fight", "no momentum yet");
  eq(els.mode.textContent, "Live", "mode");
  for (let s = 101; s <= 165; s++) { current = state({replay: false, seconds: s, n: 1, p: {...state().p, a: s < 130 ? .5 : .6}}); await get("update()"); }
  eq(els.ma.textContent, "+10.0 pp / 60s", "live momentum after a minute");
""")


def test_ringside_hotkeys_buy_and_sell_the_right_pick():
    run_ringside(r"""
  current = state({value: [{side: "b", p: .5, ask: .4, fee: .01, edge: .1, age: 1}], likely: [{side: "a", p: .6, ask: .5, fee: .01, edge: .0, age: 1}],
    paper: {positions: [{qty: 1, side: "a"}], trades: [], fees: 0, pnl: 0, session: "s", settled: false}});
  extraRoute = (path, body) => ({positions: [{qty: 1, side: "a"}], trades: [], fees: 0, pnl: 0, session: "s", settled: false});
  await get("update()");
  press("v"); await sleep(10); press("l"); await sleep(10); press("f"); await sleep(10);
  eq(calls.filter(c => c.path.startsWith("/paper")).map(c => [c.path, c.body.side ?? null, c.body.list ?? null]),
    [["/paper/buy", "b", "value"], ["/paper/buy", "a", "likely"], ["/paper/sellall", null, null]], "hotkeys");
  press("s"); eq(els.__out.textContent, "Names swapped · dark shorts now Bo", "swap says who wears dark");
  press("p"); eq(els.play.textContent, "Pause", "p toggles play in replay");
""")


MARKS = r"""
  const file = {name: "a.mp4"};
  els.file.files = [file];
  els.file.onchange();
  els.video.L.loadeddata();
  await sleep(560);
  let n = 0;
  extraRoute = (path, body) => path === "/mark" || path === "/ringside/mark"
    ? {id: body.id ?? "id" + ++n, rev: (body.expect ?? 0) + 1, prev: body.key === "b" ? "A" : null} : {};
  const marks = () => calls.filter(c => c.path.includes("mark")).map(c => [c.path, c.body]);
"""


def test_ringside_label_hotkeys_save_and_undo_by_the_server_id():
    run_ringside(
        MARKS
        + r"""
  await get("update()");
  press("u"); await sleep(20);
  press("1"); await sleep(20);
  press("2"); await sleep(20);
  press("t"); await sleep(20);
  press("x"); await sleep(20);
  press("m"); await sleep(20);
  const sent = marks().map(([p, b]) => [p, b.key ?? b.label, b.id ?? null, b.expect ?? null]);
  eq(sent, [["/mark", "p", null, null], ["/mark", "a", "id1", 1], ["/mark", "b", "id1", 2], ["/mark", "2", null, null],
    ["/mark", "f", null, null], ["/ringside/mark", "moment", null, null]], "label requests");
  eq(els.type.textContent, "Guillotine", "type name"); eq(els.mark.textContent.startsWith("R2 3:20 · Moment"), true, "mark text");
  press("z"); await sleep(20); press("z"); await sleep(20); press("z"); await sleep(20); press("z"); await sleep(20);
  press("z"); await sleep(20); press("z"); await sleep(20);
  const undone = marks().slice(6).map(([p, b]) => [p, b.key ?? b.label, b.id ?? b.undo ?? null, b.expect ?? null]);
  eq(undone, [["/ringside/mark", "undo", "id4", null], ["/mark", "u", "id3", 1], ["/mark", "u", "id2", 1], ["/mark", "a", "id1", 3],
    ["/mark", "n", "id1", 4], ["/mark", "u", "id1", 5]], "undo targets the newest entry by its server id; an edit goes back to the prior fighter");
  eq(get("marks.length"), 0, "every undone entry is dropped");
"""
    )


def test_ringside_label_keys_wait_for_a_cued_video_and_a_first_mark():
    run_ringside(
        MARKS
        + r"""
  await get("update()");
  press("1"); await sleep(20);
  eq(marks().length, 0, "fighter edit needs a mark first"); eq(els.__out.textContent, "Mark a moment first", "says why");
  els.video.readyState = 1; press("u"); await sleep(20);
  eq(marks().length, 0, "uncued video ignores the key");
  eq(els.__out.textContent, "Video is still cueing · key ignored, press again", "cueing message");
  els.video.readyState = 4; els.video.seeking = true; press("u"); await sleep(20);
  eq(marks().length, 0, "seeking video ignores the key");
  els.video.seeking = false;
  press("z"); await sleep(20); eq(els.__out.textContent, "No new marks", "nothing to undo");
  extraRoute = () => ({error: "stale"}); press("u"); await sleep(20);
  eq(els.__out.textContent, "stale", "server refusal is shown"); eq(get("marks.length"), 0, "refused mark is not kept");
"""
    )


# ------------------------------------------------------------------ the label tool


def test_label_tool_hotkeys_map_to_the_documented_labels():
    run_contact_module(r"""
  const keys = [["a", "apart"], ["c", "clinch"], ["g", "ground"], ["b", "back"], ["s", "scramble"]];
  const expect = [];
  let i = 0;
  for (const [pos] of keys) {
    await ready();
    press(pos); press(["1", "2", "3", "4", "1"][i]); press(i === 0 ? "3" : ["", "1", "2", "3", "4"][i]);
    press("Enter"); await sleep(20); i++;
  }
  eq(saves().map(s => [s.position, s.control]), [["apart", "none"], ["clinch", "A"], ["ground", "B"], ["back", "none"], ["scramble", "unclear"]], "hotkeys");
""")


def test_label_tool_extra_keys_and_submission_fields():
    run_contact_module(
        r"""
  await ready(); press("c"); press("1"); press("q"); press("5"); press("Enter"); await sleep(20);
  eq(saves()[0].attacker, null, "attacker ignored without a submission"); eq(saves()[0].sub_type, null, "type ignored without a submission");
  at = 1;
"""
        + r"""
  await ready(); press("c"); press("2"); press("x"); press("w"); press("6"); press("Enter"); await sleep(20);
  await ready(); press("g"); press("1"); press("x"); press("q"); press("7"); press("f"); press("Enter"); await sleep(20);
  await ready(); press("g"); press("3"); press("x"); press("8"); press("Enter"); await sleep(20);
  await ready(); press("g"); press("4"); press("x"); press("q"); press("5"); press("x"); press("Enter"); await sleep(20);
  const [, s2, s3, s4, s5] = saves();
  eq([s2.submission, s2.false_alarm, s2.attacker, s2.sub_type], [true, false, "B", "arm lock"], "x, w, 6");
  eq([s3.submission, s3.false_alarm, s3.attacker, s3.sub_type], [true, true, "A", "leg lock"], "q, 7, f");
  eq([s4.attacker, s4.sub_type, s4.control], [null, "other", "none"], "8, 3");
  eq([s5.submission, s5.attacker, s5.sub_type, s5.control], [false, null, null, "unclear"], "x twice clears the submission");
  await ready(); press("g"); press("1"); press("f"); press("f"); press("Enter"); await sleep(20);
  eq(saves()[5].false_alarm, false, "f twice clears the false alarm");
"""
    )


def test_label_tool_shows_the_choice_and_the_progress():
    run_contact_module(r"""
  const pressed = group => els[group].children.filter(b => b.attrs["aria-pressed"] === "true").map(b => b.value);
  eq(els.progress.textContent, "1 of 7 · today 0 · last hour 0", "start"); eq(els.bar.firstChild.style.width, "0%", "bar");
  await ready(); press("g"); press("2"); press("x"); press("w"); press("6");
  eq([pressed("position"), pressed("control"), pressed("extra"), pressed("attacker"), pressed("type")],
    [["ground"], ["B"], ["x"], ["B"], ["arm lock"]], "pressed buttons");
  eq(JSON.parse(store.draft).key, "w1", "the draft belongs to this window");
  eq(els.sub.hidden, false, "submission panel opens"); press("x"); eq(els.sub.hidden, true, "and closes");
  press("Enter"); await sleep(20);
  eq(els.progress.textContent, "2 of 7 · today 1 · last hour 1", "after a save"); eq(els.bar.firstChild.style.width, "14.285714285714286%", "bar after a save");
  eq(els.save.textContent, "Saved", "status");
  eq([pressed("position"), pressed("control")], [[], []], "the next window starts empty");
""")


def test_label_tool_ignores_modified_repeated_and_select_keys_and_uncued_clips():
    run_contact_module(r"""
  const key = (k, extra) => doc.keydown({key: k, target: {tagName: "BODY"}, preventDefault() {}, repeat: false, ...extra});
  els.clip.readyState = 1; els.clip.L.loadedmetadata(); els.clip.L.seeked(); await sleep(560);
  press("g"); press("1"); press("Enter"); await sleep(20);
  eq(saves().length, 0, "a clip that has not loaded enough is not armed"); els.clip.readyState = 4;
  els.clip.L.seeked(); await sleep(100); press("Enter"); await sleep(20);
  eq(saves().length, 0, "not armed before half a second"); await sleep(500);
  key("g", {metaKey: true}); key("2", {ctrlKey: true}); key("c", {altKey: true});
  key("c", {target: {tagName: "SELECT"}}); key("Enter", {repeat: true});
  await sleep(20); eq(saves().length, 0, "modified, select and repeated keys do nothing");
  doc.keydown({key: "Enter", target: {tagName: "BODY"}, preventDefault() {}, repeat: true}); await sleep(20);
  eq(saves().length, 0, "a held key does not submit"); press("Enter"); await sleep(20);
  eq(saves().map(s => [s.position, s.control]), [["ground", "A"]], "plain keys still work");
""")


def test_label_tool_pressing_a_chosen_option_again_clears_it():
    run_contact_module(r"""
  await ready(); press("c"); press("c"); press("Enter"); await sleep(20);
  eq(saves().length, 0, "position cleared by a second press"); eq(els.save.textContent, "Choose a position first", "says so");
  press("c"); press("1"); press("1"); press("Enter"); await sleep(20);
  eq(saves().length, 0, "control cleared by a second press"); eq(els.save.textContent.startsWith("Choose who has control"), true, "asks for control");
""")


def test_label_tool_request_ids_are_new_per_window_and_reused_on_retry():
    run_contact_module(r"""
  await ready(); press("g"); press("1");
  down = new TypeError("Failed to fetch"); press("Enter"); await sleep(20);
  eq(els.alert.hidden, false, "failure banner shown"); eq(els.why.textContent, "Save failed: cannot reach the server. Your label is kept.", "why");
  eq(els.save.textContent, "Save failed", "status");
  down = null; await els.retry.onclick(); await sleep(20);
  const [first, second] = saves();
  eq(first.request_id, second.request_id, "retry keeps its request id");
  eq([first.key, second.key, second.position, second.control], ["w1", "w1", "ground", "A"], "the failed draft is what is retried");
  eq(els.alert.hidden, true, "banner cleared by the next window"); eq(els.save.textContent, "Saved", "saved");
  await ready(); press("g"); press("1"); press("Enter"); await sleep(20);
  const third = saves()[2];
  eq(third.key, "w2", "next window"); eq(third.request_id === second.request_id, false, "a new window gets a new request id");
  eq(saves().length, 3, "no extra posts");
""")


def test_label_tool_double_enter_posts_once_and_freezes_the_draft():
    run_contact_module(r"""
  await ready(); press("g"); press("1");
  delay = 40; down = new TypeError("Failed to fetch");
  press("Enter"); press("Enter"); press("l"); press("a"); press("2"); press("u"); press("x");
  eq(els.enter.attrs["aria-disabled"], "true", "enter button disabled while saving");
  await sleep(120);
  eq(saves().length, 1, "double submit posts once"); eq(undos().length, 0, "undo is frozen while saving");
  eq(els.enter.attrs["aria-disabled"] ?? null, null, "button enabled again");
  delay = 0; down = null; press("Enter"); await sleep(30);
  const [a, b] = saves();
  eq([b.position, b.control, b.submission, b.request_id], ["ground", "A", false, a.request_id], "frozen keys changed nothing");
""")


def test_label_tool_refuses_to_save_before_the_clip_is_cued_or_the_choice_is_complete():
    run_contact_module(
        r"""
  press("g"); press("1"); press("Enter"); await sleep(20);
  eq(saves().length, 0, "not armed"); eq(els.save.textContent, "Window still loading · key ignored, press again", "loading message");
  await ready(); press("Enter"); await sleep(20);
  eq(saves().length, 1, "armed after half a second");
"""
        + r"""
  await ready(); press("g"); press("Enter"); await sleep(20);
  eq(saves().length, 1, "ground without control is not saved");
  eq(els.save.textContent, "Choose who has control (1 A, 2 B, 3 none, 4 unclear)", "asks");
  press("Enter"); eq(saves().length, 1, "still nothing");
  press("Escape"); press("a"); press("Enter"); await sleep(20);
  eq(saves().at(-1).control, "none", "apart saves with no control");
"""
    )


def test_label_tool_repeat_last_reuses_the_label_but_not_the_request_id():
    run_contact_module(r"""
  await ready(); press("l"); await sleep(20);
  eq(els.save.textContent, "Nothing to repeat yet", "nothing yet"); eq(saves().length, 0, "no post");
  press("g"); press("2"); press("Enter"); await sleep(20);
  await ready(); press("l"); await sleep(20);
  const [a, b] = saves();
  eq([b.key, b.position, b.control], ["w2", "ground", "B"], "same label for the next window");
  eq(b.request_id === a.request_id, false, "new request id");
  eq(JSON.parse(store.last), {position: "ground", control: "B"}, "remembered across reloads");
  eq(b.submission, false, "repeat carries no submission");
""")


def test_label_tool_undo_retry_and_new_ids():
    run_contact_module(r"""
  await ready(); press("g"); press("1"); press("Enter"); await sleep(20);
  down = new DOMException("Timed out", "TimeoutError"); press("u"); await sleep(20);
  eq(els.why.textContent, "Undo failed: the server took too long.", "timeout wording");
  down = null; await els.retry.onclick(); await sleep(20);
  eq(undos()[0].request_id, undos()[1].request_id, "retry keeps id");
  await ready(); press("u"); await sleep(20);
  eq(undos().length, 3, "undo works again"); eq(undos()[2].request_id === undos()[1].request_id, false, "next undo gets a new id");
  eq(JSON.parse(store.draft).choice.position, null, "the window shown after an undo starts empty");
""")


def test_label_tool_finished_queue_still_allows_undo_but_nothing_else():
    run_contact_module(r"""
  at = 7; down = null;
  els.retry.onclick = null;
  await els.undo.onclick(); await sleep(20);
  eq(undos().length, 1, "undo from the finished screen"); eq(els.save.textContent, "Undone", "says so");
  at = 7; press("Enter"); press("g"); await sleep(10); eq(saves().length, 0, "no save without a window");
""")


def test_label_tool_resumes_a_draft_for_the_same_window_only():
    script = (
        DOM
        + CONTACT_ENV
        + r"""
store.draft = JSON.stringify({key: "w1", choice: {position: "back", control: "B", x: false, f: true, attacker: null, sub_type: null, rid: "keep"}});
await (async () => {"""
        + contact_script()
        + r"""})();
await sleep(20); await ready(); press("Enter"); await sleep(20);
eq(saves()[0].request_id, "keep", "draft request id kept"); eq([saves()[0].position, saves()[0].false_alarm], ["back", true], "draft kept");
console.log("ok"); process.exit(0);
"""
    )
    assert node(script, module=True).strip() == "ok"
    stale = script.replace('key: "w1"', 'key: "old"')
    assert (
        node(
            stale.replace(
                'eq(saves()[0].request_id, "keep", "draft request id kept"); eq([saves()[0].position, saves()[0].false_alarm], ["back", true], "draft kept");',
                'eq(saves().length, 0, "another window ignores the draft");',
            ),
            module=True,
        ).strip()
        == "ok"
    )


# ------------------------------------------------------------------ the static site scripts

MATCHUP_SETUP = r"""
const M = %s;
const els = {};
const el = id => els[id] ??= {value: "", innerHTML: "", textContent: "", listeners: {}, addEventListener(e, f) { this.listeners[e] = f; }};
el("model-data").textContent = JSON.stringify(M);
global.document = {getElementById: el};
global.location = {hash: %s}; global.history = {replaceState(a, b, h) { global.location.hash = h; }};
"""


def run_matchup(model, a, b, hash_=""):
    js = site.MATCHUP_JS.removeprefix("<script>").removesuffix("</script>")
    setup = MATCHUP_SETUP % (json.dumps(model), json.dumps(hash_))
    return json.loads(node(setup + f"el('f1').value = {json.dumps(a)}; el('f2').value = {json.dumps(b)};" + js
                           + "\nels.f1.listeners.change();\nconsole.log(JSON.stringify({html: els.result.innerHTML, hash: location.hash, list: els['fighter-list'].innerHTML}));"))  # fmt: skip


MODEL = {
    "features": ["elo_logit", "reach_in_diff"], "coef": [2.0, 0.5], "scale": [1.0, 2.0], "side": ["ufc_fights", "reach_in", "sig_landed_pm", "sig_absorbed_pm",
        "td_per15", "td_defence"],
    "fighters": {
        "Ann": {"elo": 1500, "dob": None, "last": None, "v": [10, 70, 4.256, 3.5, 1.234, 0.756]},
        "Bo": {"elo": 1400, "dob": None, "last": None, "v": [3, 70, None, 2.2, 0.0, 0.5]},
        "Cy <b>": {"elo": 1400, "dob": None, "last": None, "v": [3, 74, 1, 1, 1, 1]},
    },
}  # fmt: skip


def test_matchup_names_the_favourite_and_pairs_each_probability_with_its_fighter():
    ann_bo = run_matchup(MODEL, "Ann", "Bo")["html"]
    # z = 2 * (100 * ln10 / 400) = 1.1513, equal reach, so Ann wins 76.0%; Elo alone says 64%
    assert '<div class="mu-headline">Ann 76%</div>' in ann_bo
    assert "Ann 76.0% &middot; Bo 24.0% &middot; Elo alone: 64% for Ann" in ann_bo
    assert 'style="width:76.0%"' in ann_bo
    bo_ann = run_matchup(MODEL, "Bo", "Ann")["html"]
    assert '<div class="mu-headline">Ann 76%</div>' in bo_ann
    assert "Bo 24.0% &middot; Ann 76.0% &middot; Elo alone: 36% for Bo" in bo_ann
    assert 'style="width:24.0%"' in bo_ann
    assert re.search(r'<td>Elo</td><td class="num">1500</td><td class="num">1400</td>', ann_bo)


def test_matchup_uses_the_difference_of_the_first_fighter_minus_the_second():
    html = run_matchup(MODEL, "Cy <b>", "Bo")["html"]
    # equal Elo: z = 0.5 * (74 - 70) / 2 = 1, so the first fighter has 73.1%
    assert "Bo 26.9%" in html and "73.1%" in html


def test_matchup_table_rounds_each_stat_to_its_own_precision():
    html = run_matchup(MODEL, "Ann", "Bo")["html"]
    row = lambda label: re.search(
        rf"<tr><td>{re.escape(label)}</td><td class=\"num\">([^<]*)</td><td class=\"num\">([^<]*)</td></tr>",
        html,
    ).groups()
    assert row("UFC fights") == ("10", "3")
    assert row("Age") == ("–", "–")
    assert row("Reach (in)") == ("70", "70")
    assert row("Strikes landed / min") == ("4.26", "–")
    assert row("Strikes absorbed / min") == ("3.50", "2.20")
    assert row("Takedowns / 15 min") == ("1.23", "0.00")
    assert row("Takedown defence") == ("0.76", "0.50")
    assert row("Days since last fight") == ("–", "–")


def test_matchup_escapes_names_in_the_result_and_the_datalist():
    out = run_matchup(MODEL, "Cy <b>", "Ann")
    assert "<b>" not in out["html"] and "Cy &#60;b&#62;" in out["html"]
    assert 'value="Cy &#60;b&#62;"' in out["list"] and "<b>" not in out["list"]
    quote = {**MODEL, "fighters": {**MODEL["fighters"], "Q\"'&": MODEL["fighters"]["Cy <b>"]}}
    assert "&#34;" in run_matchup(quote, "Q\"'&", "Ann")["list"]
    assert (
        "&#38;" in run_matchup(quote, "Q\"'&", "Ann")["html"]
        and "&#39;" in run_matchup(quote, "Q\"'&", "Ann")["html"]
    )


def test_matchup_rejects_unknown_or_identical_fighters_and_reads_the_link():
    for a, b in [("Ann", "Ann"), ("Ann", "Nobody"), ("", "Bo"), ("constructor", "Bo")]:
        assert "Pick two different fighters" in run_matchup(MODEL, a, b)["html"]
    out = run_matchup(MODEL, "Ann", "Bo")
    assert out["hash"] == "#Ann|Bo"
    # a link pre-selects both fighters; a name that is not in the list is ignored
    setup = MATCHUP_SETUP % (json.dumps(MODEL), json.dumps("#Bo|Ann"))
    js = site.MATCHUP_JS.removeprefix("<script>").removesuffix("</script>")
    got = node(
        setup
        + "el('f1').value='x'; el('f2').value='y';"
        + js
        + "\nconsole.log(els.f1.value + '|' + els.f2.value);"
    ).strip()
    assert got == "Bo|Ann"
    bad = node(
        setup.replace('"#Bo|Ann"', '"#Bo|Nobody"')
        + "el('f1').value='x'; el('f2').value='y';"
        + js
        + "\nconsole.log(els.f1.value + '|' + els.f2.value);"
    ).strip()
    assert bad == "Bo|y"


def run_timemachine(events, clicks="", hash_=""):
    js = site.TIMEMACHINE_JS.removeprefix("<script>").removesuffix("</script>")
    harness = (
        "const els = {}; const mk = id => els[id] || (els[id] = {id, value: '0', innerHTML: '', listeners: {}, addEventListener(e, f) { this.listeners[e] = f; }});"
        f"global.document = {{getElementById: mk}}; mk('events').textContent = {json.dumps(json.dumps(events))};"
        f"global.history = {{replaceState(a, b, h) {{ global.location.hash = h; }}}}; global.location = {{hash: {json.dumps(hash_)}}};"
        f"{js}\n{clicks}\nconsole.log(JSON.stringify({{html: els.night.innerHTML, sel: els.event.value, opts: els.event.innerHTML, hash: location.hash}}));"
    )
    return json.loads(node(harness))


CARDS = [
    ["2020-02-02", "Night <2>", [["X<i>", "Y", 0.502, 0.498, None, 1], ["P", "Q", 0.498, 0.6, 0.2, 2], ["R", "S", 0.25, 0.5, 0.9, 0]]],
    ["2020-01-01", "Night 1", [["A", "B", 0.7, 0.7, 0.7, 1]]],
    ["2019-12-01", "Night 0", [["C", "D", 0.6, 0.6, 0.6, 0]]],
]  # fmt: skip


def test_time_machine_orients_every_percentage_to_the_pick_and_handles_ties():
    out = run_timemachine(CARDS)
    html = out["html"]
    assert "Night &#60;2&#62;" in html and "X&#60;i&#62;" not in html.replace("X&#60;i&#62;", "")
    cells = re.findall(r'data-label="(Model|Elo|Market)">([^<]*)</td>', html)
    # 0.502 picks X; 0.498 picks Q, whose chance is 50.2%; 0.25 picks S, whose chance is 75%
    assert cells[:3] == [("Model", "&gt;50%"), ("Elo", "&lt;50%"), ("Market", "–")]
    assert cells[3:6] == [("Model", "&gt;50%"), ("Elo", "40%"), ("Market", "80%")]
    assert cells[6:9] == [("Model", "75%"), ("Elo", "50%"), ("Market", "10%")]
    picks = re.findall(r'class="p">([^<]*)</td>', html)
    winners = re.findall(r'class="w">([^<]*)</td>', html)
    assert picks == ["X&#60;i&#62;", "Q", "S"] and winners == ["X&#60;i&#62;", "Q", "S"]
    assert "model 3/3, Elo 0/3, market 1/2" in html
    assert html.count('title="Right"') == 3 and html.count('title="Wrong"') == 0


def test_time_machine_buttons_walk_older_and_newer_without_leaving_the_list():
    older = "els.prev.listeners.click();"
    assert run_timemachine(CARDS, older)["sel"] == 1
    assert run_timemachine(CARDS, older * 5)["sel"] == 2
    newer = "els.event.value = '2'; els.next.listeners.click();"
    assert run_timemachine(CARDS, newer)["sel"] == 1
    assert run_timemachine(CARDS, "els.next.listeners.click();")["sel"] == 0
    picked = run_timemachine(CARDS, "els.event.value = '2'; els.event.listeners.change();")
    assert "Night 0" in picked["html"] and picked["hash"] == "#2"
    assert "Night 1" in run_timemachine(CARDS, hash_="#1")["html"]
    assert "Night &#60;2&#62;" in run_timemachine(CARDS, hash_="#9")["html"]
    assert run_timemachine(CARDS, hash_="#abc")["hash"] == "#0"


def test_time_machine_escapes_ampersands_and_quotes_in_names():
    html = run_timemachine([["2020-01-01", 'Tom & "Jerry"', [["A&B", "C'D", 0.7, 0.7, 0.7, 1]]]])["html"]
    assert "Tom &#38; &#34;Jerry&#34;" in html and "A&#38;B vs C&#39;D" in html


def test_time_machine_scores_a_wrong_pick_as_wrong():
    html = run_timemachine([["2020-01-01", "N", [["A", "B", 0.7, 0.3, 0.3, 0]]]])["html"]
    assert html.count('title="Wrong"') == 1 and html.count('title="Right"') == 0
    assert "model 0/1, Elo 1/1, market 1/1" in html


def test_ringside_shows_the_video_model_reads_for_the_right_fighter():
    run_ringside(r"""
  current = state({vision: {available: true, trained: true, position_trained: true, submission_attempt: [.3, .1], position: "clinch", position_confidence: .8}});
  await get("update()");
  eq(els.sub0.textContent, "Ann 30.0%", "sub0"); eq(els.sub1.textContent, "Bo 10.0%", "sub1");
  eq(els.position.textContent, "Position · clinch · 80.0%", "position");
  eq(els.forecasttag.textContent, "video model trained", "tag");
  current = state({vision: {available: true, trained: false, position_trained: false, submission_attempt: null}});
  await get("update()");
  eq(els.position.textContent, "Position · not trained yet", "untrained position");
  eq(els.sub0.textContent, "Ann —", "untrained sub0");
""")


def test_ringside_ignores_repeats_and_typing_in_fields():
    run_ringside(r"""
  current = state({value: [{side: "b", p: .5, ask: .4, fee: .01, edge: .1, age: 1}]});
  extraRoute = () => ({positions: [], trades: [], fees: 0, pnl: 0, session: "s", settled: false});
  await get("update()");
  doc.keydown({key: "v", target: {tagName: "BODY"}, preventDefault() {}, repeat: true}); await sleep(10);
  doc.keydown({key: "v", target: {tagName: "INPUT"}, preventDefault() {}, repeat: false}); await sleep(10);
  doc.keydown({key: "v", target: {tagName: "SELECT"}, preventDefault() {}, repeat: false}); await sleep(10);
  doc.keydown({key: "v", ctrlKey: true, target: {tagName: "BODY"}, preventDefault() {}, repeat: false}); await sleep(10);
  doc.keydown({key: "v", metaKey: true, target: {tagName: "BODY"}, preventDefault() {}, repeat: false}); await sleep(10);
  doc.keydown({key: "v", altKey: true, target: {tagName: "BODY"}, preventDefault() {}, repeat: false}); await sleep(10);
  eq(calls.filter(c => c.path === "/paper/buy").length, 0, "no buy");
  doc.keydown({key: "V", target: {tagName: "BODY"}, preventDefault() {}, repeat: false}); await sleep(10);
  eq(calls.filter(c => c.path === "/paper/buy").length, 1, "capital letter still buys");
""")


def test_ringside_jumping_back_starts_a_new_ledger_session_and_the_plot_click_maps_to_time():
    run_ringside(r"""
  extraRoute = () => ({positions: [], trades: [], fees: 0, pnl: 0, session: "s2", settled: false});
  await get("update()");
  get("offset = 60");
  await get("jump(59.5)"); await get("jump(100)"); await sleep(10);
  eq(calls.filter(c => c.path === "/paper/rewind").length, 0, "forward and tiny moves keep the session");
  await get("jump(10)"); await sleep(10);
  eq(calls.filter(c => c.path === "/paper/rewind").map(c => c.body), [{o: 10}], "a real jump back rewinds");
  await els.plot.onclick({currentTarget: els.plot, clientX: 25});
  eq(get("offset"), 150, "a click a quarter along a ten-minute fight is 2:30");
""")


def test_ringside_label_key_pressed_just_after_cueing_is_ignored():
    run_ringside(
        MARKS.replace("await sleep(560);", "await sleep(100);")
        + r"""
  press("u"); await sleep(20);
  eq(marks().length, 0, "too soon"); eq(els.__out.textContent, "Video is still cueing · key ignored, press again", "says why");
  await sleep(500); press("u"); await sleep(20);
  eq(marks().length, 1, "half a second later it is accepted");
"""
    )


def test_time_machine_rounds_close_calls_to_the_right_side_of_half():
    card = [
        [
            "2020-01-01",
            "N",
            [
                ["A", "B", 0.507, 0.4951, 0.5, 1],
                ["C", "D", 0.9, 0.495, 0.4949, 1],
                ["E", "F", 0.5, 0.5, 0.996, 1],
            ],
        ]
    ]
    cells = re.findall(r'data-label="(?:Model|Elo|Market)">([^<]*)</td>', run_timemachine(card)["html"])
    assert cells == ["51%", "&lt;50%", "50%", "90%", "&lt;50%", "49%", "50%", "50%", "100%"]


def test_exit_checks_require_a_choice_and_cued_exit_and_undo_the_saved_id():
    page = CONTACT.with_name("exits.html").read_text()
    script = re.search(r'<script type="module">\n(.*)</script>', page, re.DOTALL).group(1)
    scenario = r"""
    const frame = {fight:"f", key:"k", t:8, boxes:[[0,0,100,100], null]};
    let count = 0;
    const route = async (path, body) => {
      if (path === "/state") return {names:{f:["Ann","Bo"]}};
      if (path === "/save") count++;
      if (path === "/undo") count--;
      return {item: count ? null : frame, total:1, done:count, undo: count ? "last" : null};
    };
    """
    check = r"""
    const video = els.clip, overlay = [];
    video.videoWidth=1920; video.videoHeight=1080;
    els.marks.getContext = () => ({scale: (...xy) => overlay.push(xy), strokeRect(){}, fillRect(){},
      fillText: name => overlay.push(name)});
    for (const [key, out] of [["c","ok"],["s","swap"],["l","lost"]]) {
      video.onloadedmetadata();
      eq(video.currentTime,5,"lead-in");
      press("Enter"); await flush();
      eq(count,0,"uncued");
      video.currentTime=8;
      video.ontimeupdate();
      video.onseeked();
      eq(overlay.splice(0),[[3,3],"A"],"scale to footage and omit lost slot");
      eq(els.marks.hidden,false,"show at separation");
      press("r");
      eq([video.currentTime,els.marks.hidden],[5,true],"hide on replay");
      press("Enter"); await flush();
      eq(count,0,"no default or carried choice");
      press(key); press("Enter"); press("Enter"); await flush();
      eq(count,1,"saved once");
      eq(calls.at(-1).body.outcome,out,"key mapping");
      press("u"); await flush();
      eq(calls.at(-1).body.target,"last","undo target");
    }
    console.log("ok");
    """
    assert (
        node(
            DOM + scenario + "await (async () => {" + script + "})();\nawait flush();" + check, module=True
        ).strip()
        == "ok"
    )


def test_failed_contact_undo_keeps_draft_for_reload():
    run_contact_module("""
    press("g"); press("2"); press("x"); press("q");
    const draft = store.draft;
    down = new TypeError("Failed to fetch");
    await els.undo.onclick();
    eq(els.alert.hidden, false, "undo failed");
    eq(store.draft, draft, "reload can recover the current answer");
    """)


def test_contact_video_encodes_current_and_upcoming_fight_ids():
    env = CONTACT_ENV.replace('fight: "f"', 'fight: "card #2"').replace("names: {f:", 'names: {"card #2":')
    env = env.replace("upcoming: null", "upcoming: items[1]")
    node(
        DOM
        + env
        + "await (async () => {"
        + contact_script()
        + """})(); await flush();
        eq([els.clip.src, els.spare.src], ["/video?card%20%232", "/video?card%20%232"], "whole fight IDs");
        """,
        module=True,
    )


def test_speed_picker_does_not_log_attempts():
    page = CONTACT.with_name("label.html").read_text()
    script = re.search(r'<script type="module">\n(.*)</script>', page, re.DOTALL).group(1)
    node(
        DOM
        + """
        const route = async path => path === "/state"
          ? {video:"v.mp4", names:["Ann","Bo"], duration:60, fps:30, keys:{"1":"rear naked choke"}}
          : {moments:[], t:5, fighter:"B", label:"attempt"};
        """
        + script
        + """
        els.clip.duration = 60;
        els.clip.currentTime = 5;
        press("b");
        doc.keydown({key:"1", target:{tagName:"SELECT"}, preventDefault(){}});
        eq(calls.length, 1, "only the initial state request");
        press("1"); await flush();
        const attempt = calls.find(c => c.path === "/mark").body;
        eq([attempt.fighter,attempt.t,attempt.key], ["B",5,"1"], "attempt at the displayed time");
        """,
        module=True,
    )


def test_keyboard_retry_of_failed_undo_never_submits_the_draft():
    run_contact_module("""
    await ready(); press("a"); press("Enter"); await sleep(20);
    await ready(); press("g"); press("2");
    down = new TypeError("Failed to fetch");
    await els.undo.onclick();
    down = null;
    let prevented = false;
    els.retry.tagName = "BUTTON";
    doc.keydown({key:"Enter", target:els.retry, preventDefault(){prevented = true}});
    if (!prevented) await els.retry.onclick();
    await sleep(20);
    eq(saves().length, 1, "Enter on Retry must not save the draft");
    eq(undos(), [undos()[0], undos()[0]], "retry the failed undo");
    """)


def test_replay_during_initial_contact_cue_can_still_arm():
    node(
        DOM
        + CONTACT_ENV
        + """
        const video = els.clip = mk("video"), events = new EventTarget();
        video.addEventListener = events.addEventListener.bind(events);
        await (async () => {
        """
        + contact_script()
        + """
        })(); await flush();
        events.dispatchEvent(new Event("loadedmetadata"));
        events.dispatchEvent(new Event("seeked"));
        await sleep(450); press("r"); video.seeking = true;
        await sleep(100); press("a"); press("Enter");
        eq(saves().length, 0, "no answer while seeking");
        video.seeking = false; events.dispatchEvent(new Event("seeked"));
        await sleep(499); press("Enter");
        eq(saves().length, 0, "wait for the full half-second after replay");
        await sleep(1); press("Enter"); await flush();
        eq(saves().length, 1, "replay must not permanently block saving");
        """,
        module=True,
    )
