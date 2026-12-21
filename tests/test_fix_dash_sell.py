"""Regression coverage for sell-all during a pending paper buy."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="node missing")
def test_sell_all_reports_pending_buy_and_can_be_retried():
    src = (Path(__file__).resolve().parents[1] / "dashboard" / "ringside.js").read_text()
    logic = src[src.index("let paperBusy") : src.index("function clockText(")]
    harness = """
import assert from "node:assert/strict";
let offset = 0, d, finishBuy;
const notes = [], posts = [];
const say = text => notes.push(text);
const renderPaper = () => {};
globalThis.fetch = path => {
  posts.push(path);
  if (path === "/paper/buy") {
    return new Promise(resolve => {
      finishBuy = () => resolve({json: async () => ({positions: [{qty: 10}]})});
    });
  }
  return Promise.resolve({json: async () => ({positions: []})});
};
"""
    scenario = """
for (const positions of [[{qty: 5}], []]) {
  d = {value: [{side: "a"}], paper: {positions}};
  notes.length = 0;
  posts.length = 0;
  const buying = buy("value");

  await sellAll();

  assert.deepEqual(posts, ["/paper/buy"]);
  assert.deepEqual(notes, ["Sell-all blocked while a paper order is pending. Try again once it finishes."]);

  finishBuy();
  await buying;
  await sellAll();

  assert.deepEqual(posts, ["/paper/buy", "/paper/sellall"]);
  assert.equal(d.paper.positions.length, 0);
  assert.equal(notes.at(-1), "Paper positions closed at the bid");
}
"""
    out = subprocess.run(
        ["node", "--input-type=module", "-e", harness + logic + scenario],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert out.returncode == 0, out.stdout + out.stderr
