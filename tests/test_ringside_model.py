"""The ringside page says which model made the win forecast, and how old its fight history is."""

import json
import shutil

import pytest
from test_mut_js import DOM, RINGSIDE, RINGSIDE_ENV, node

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node missing")

HOSTILE = '<img src=x onerror="alert(1)">'


def basis(extra):
    """The text of the forecast line, and of its highlighted part, for one state."""
    script = (
        DOM
        + RINGSIDE_ENV.replace("RSPATH", str(RINGSIDE))
        + f"""
(async () => {{
  current = state({json.dumps(extra)});
  await sleep(30);  // the page fetches its first state on load
  const el = els.basis, kids = el.children;
  const text = kids.length ? kids.map(c => c.textContent ?? c).join("") : el.textContent;
  console.log(JSON.stringify([text, kids.find(c => c.className === "attention")?.textContent ?? ""]));
}})();"""
    )
    return json.loads(node(script).strip().splitlines()[-1])


def model(winner, why="", through="2026-12-12"):
    return {"model": {"winner": winner, "why": why, "history_through": through}}


@pytest.mark.parametrize(
    ("extra", "text", "flag"),
    [
        (
            {"through": 2, **model("combined")},
            "Win forecast · After round 2 · Elo 1 / 2 · History through 12 Dec 2026",
            "",
        ),
        (
            {"through": 1, **model("shipped", "round detail missing")},
            (
                "Win forecast · After round 1 · Earlier model: round detail missing"
                " · Elo 1 / 2 · History through 12 Dec 2026"
            ),
            " · Earlier model: round detail missing",
        ),
        (
            {"through": 0, **model("elo", "no completed round", None)},
            "Win forecast · Pre-fight Elo · Elo 1 / 2",
            "",
        ),
        (
            {"through": 1, **model("combined", "round 2 totals were missed", None)},
            "Win forecast · After round 1 · round 2 totals were missed · Elo 1 / 2",
            " · round 2 totals were missed",
        ),
        ({}, "Win forecast after R1 · Elo 1 / 2", ""),
        ({"through": 0}, "Pre-fight Elo · Elo 1 / 2", ""),
    ],
    ids=["combined", "shipped", "elo", "missed-round", "old-recording", "old-recording-pre-fight"],
)
def test_forecast_line(extra, text, flag):
    assert basis({"history": [1, 2], **extra}) == [text, flag]


def test_reason_is_inserted_as_text():
    # The fake page's innerHTML setter drops the children, so markup parsing would lose the string.
    flag = basis(model("shipped", HOSTILE))[1]
    assert flag == " · Earlier model: " + HOSTILE
    assert "innerHTML" not in RINGSIDE.read_text()
