"""The Pages demo is a frozen export, independent of the server and local archive."""

import itertools
import json
from pathlib import Path

import pytest

from ufc_analyzer.layout import NAV


def test_public_replay():
    docs = Path(__file__).parents[1] / "docs"
    for href, _ in NAV:
        assert 'href="ringside.html"' in (docs / href).read_text()
    html = (docs / "ringside.html").read_text()
    fights = json.loads(html.split('id="fight-data">')[1].split("</script>")[0])
    assert len(fights) == 3
    for fight in fights:
        assert fight["day"].startswith("2026-")
        frames = fight["frames"]
        assert frames[0]["offset"] == 0 and frames[-1]["phase"] == "Ended"
        assert all(a["offset"] < b["offset"] for a, b in itertools.pairwise(frames))
        for frame in frames:
            # "model" names the winner model; an export made before it existed lacks the key.
            assert set(frame) - {"model"} == {
                "p", "n", "seconds", "phase", "through", "stats", "mass", "risk", "offset",
            }  # fmt: skip
            assert frame["through"] < frame["n"]
            assert bool(frame["through"]) == bool(frame["stats"])
            assert frame["p"]["a"] + frame["p"]["b"] == pytest.approx(1)
    start = next(f for f in fights[0]["frames"] if f["through"])
    assert start["offset"] == 440
    assert start["p"]["b"] == pytest.approx(0.622448)
