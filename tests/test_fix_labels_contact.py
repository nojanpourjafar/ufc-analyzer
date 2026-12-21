"""A delayed contact save must repeat the label that actually went to the server."""

import re
import shutil
import subprocess

import pytest
from test_contact_page import HARNESS, PAGE


@pytest.mark.skipif(not shutil.which("node"), reason="node missing")
def test_pending_save_freezes_choices_and_repeats_submitted_label():
    script = re.search(r'<script type="module">\n(.*)</script>', PAGE.read_text(), re.DOTALL).group(1)
    setup = HARNESS[: HARNESS.index('press("a");')]
    seed = 'store.last = JSON.stringify({position: "apart", control: "none"});\n'
    scenario = """
import assert from "node:assert/strict";
let finish;
global.fetch = async (path, init) => {
  assert.equal(path, "/save");
  posts.push(JSON.parse(init.body));
  if (posts.length === 1) await new Promise(resolve => { finish = resolve; });
  return {ok: true, json: async () => ({...view, item: {...item, key: "w2"}})};
};
press("g"); press("1");
const draft = store.draft;
const pending = els.enter.onclick();
press("c"); press("2"); press("x"); press("l");
assert.equal(store.draft, draft);
finish();
await pending;
assert.equal(posts.length, 1);
const {position, control} = posts[0];
assert.deepEqual(JSON.parse(store.last), {position, control});
press("c");
assert.equal(JSON.parse(store.draft).choice.position, "clinch");
clip.on.loadedmetadata(); clip.on.seeked(); await sleep(600);
press("l");
assert.equal(posts[1].position, position);
assert.equal(posts[1].control, control);
"""
    out = subprocess.run(
        ["node", "--input-type=module", "-e", setup.replace("SCRIPT", seed + script) + scenario],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert out.returncode == 0, out.stdout + out.stderr
