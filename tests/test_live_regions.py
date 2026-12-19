"""setText writes only when the text changed, so live regions announce real changes only."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

D = Path(__file__).resolve().parents[1] / "dashboard"
PAGES = {
    "ringside.js": r"function setText.*?\n",
    "contact.html": r"const setText = .*?\n",
}


@pytest.mark.skipif(not shutil.which("node"), reason="node missing")
@pytest.mark.parametrize("page", PAGES)
def test_set_text_writes_only_on_change(page):
    fn = re.search(PAGES[page], (D / page).read_text()).group(0)
    script = (
        fn
        + """
let writes = 0, v = "";
const el = {get textContent() { return v; }, set textContent(x) { writes++; v = x; }};
for (const t of ["Saved", "Saved", "Saved", "", "", "Saved"]) setText(el, t);
console.log(writes);"""
    )
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "3"


def test_proof_tables_are_focusable_regions():
    src = (D / "proof.js").read_text()
    assert "scroller.tabIndex = 0" in src and '"region"' in src and 'aria-label", b.title' in src
