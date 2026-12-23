"""Exercise the exit reviewer with the dashboard DOM and playback clock."""

import re
import shutil

import pytest

from tests.test_mut_js import CONTACT, DOM, node

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node missing")

SCENARIO = r"""
const frame = {fight:"f", key:"exit-8", t:8, boxes:[[410,30,80,200],[15,45,110,210]]};
const saved = "a".repeat(32);
let down = false;
const route = async path => {
  if (path === "/state") return {names:{f:["Zoe","Ann"]}};
  if (path === "/save") {
    if (down) throw new TypeError("Failed to fetch");
    return {item:null, total:1, done:1, undo:saved};
  }
  return {item:frame, total:1, done:0, undo:null};
};
await (async () => { SCRIPT })();
await flush();
const video = els.clip, marks = [];
Object.assign(video, {videoWidth:1280, videoHeight:720,
  pause() { this.paused = true; }, async play() { this.paused = false; }});
els.marks.getContext = () => ({
  scale: (...xy) => marks.push(xy), strokeRect: (...box) => marks.push(box),
  fillRect() {}, fillText: (...label) => marks.push(label)
});
video.onloadedmetadata();
function separate() {
  video.currentTime = 7.9;
  video.ontimeupdate();
  eq(video.paused, false, "still playing");
  video.currentTime = 8.1;
  video.ontimeupdate();
  eq([video.paused, video.currentTime], [true,8], "pause and seek back to separation");
  eq(els.save.disabled, true, "seek still pending");
  video.onseeked();
}
"""


def run_exit(check):
    page = CONTACT.with_name("exits.html").read_text()
    script = re.search(r'<script type="module">\n(.*)</script>', page, re.DOTALL).group(1)
    node(DOM + SCENARIO.replace("SCRIPT", script) + check, module=True)


def test_separation_overlay_preserves_slot_order_and_omits_missing_box():
    run_exit("""
    eq(els.who.textContent, "A · Zoe   /   B · Ann   /   8 s", "names in slot order");
    separate();
    eq(els.marks.hidden, false, "marks visible");
    eq(marks.splice(0), [[2,2],[410,30,80,200],["A",414,50],[15,45,110,210],["B",19,65]], "slots");
    eq(els.save.disabled, true, "no answer");
    press("Enter");
    eq(calls.length, 2, "no default save");
    frame.boxes[0] = null;
    press("R");
    separate();
    eq(marks, [[2,2],[15,45,110,210],["B",19,65]], "only B");
    """)


def test_answer_requires_frame_and_double_enter_saves_once_then_undo_targets_saved_id():
    run_exit("""
    for (const [key,outcome] of [["C","ok"],["S","swap"],["L","lost"]]) {
      calls.length = 0;
      press(key);
      eq(els.save.disabled, true, "answer before separation");
      press("Enter");
      eq(calls, [], "no premature save");
      separate();
      eq(els.save.disabled, false, "answer and frame ready");
      press("Enter"); press("Enter"); await flush();
      eq(calls.length, 1, "one save");
      const {path,body} = calls[0];
      eq([path,body.key,body.outcome], ["/save","exit-8",outcome], "answer");
      press("U"); await flush();
      eq(calls[1], {path:"/undo",body:{target:saved}}, "server undo target");
      video.onloadedmetadata();
    }
    """)


def test_failed_save_keeps_item_and_retries_same_request():
    run_exit("""
    separate();
    down = true;
    press("S"); press("Enter"); await flush();
    const first = calls.at(-1);
    eq(first.path, "/save", "attempted save");
    eq(/^[a-f0-9]{32}$/.test(first.body.request_id), true, "valid request id");
    eq(els.choices.hidden, false, "item kept");
    eq(els.swap.getAttribute("aria-pressed"), "true", "choice kept");
    down = false;
    calls.length = 0;
    press("Enter"); await flush();
    eq(calls, [first], "same item, choice and request id");
    eq(els.empty.textContent, "All exits checked", "advanced after retry");
    """)


def test_hundred_exits_seek_within_loaded_fight():
    run_exit("""
    video.setAttribute("src", video.src);
    let done = 0;
    global.fetch = async (path, init) => {
      const body = JSON.parse(init.body);
      eq([path, body.key, body.outcome], ["/save", "exit-" + (8 + done * 5), "ok"], "current answer");
      done++;
      const t = 8 + done * 5;
      const item = done === 100 ? null : {...frame, t, key:"exit-" + t};
      return {ok:true, json:async () => ({item, total:100, done, undo:body.request_id})};
    };
    for (let i = 0; i < 100; i++) {
      const t = 8 + i * 5;
      eq([video.currentTime, video.paused], [t - 3, false], "next lead-in without reloading metadata");
      video.currentTime = t + 0.1;
      video.ontimeupdate();
      video.onseeked();
      eq(els.save.disabled, true, "fresh choice required");
      press("C"); press("Enter"); await flush();
    }
    eq(els.progress.textContent, "100 of 100 checked", "every answer counted once");
    """)
