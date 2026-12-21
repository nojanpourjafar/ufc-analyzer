"""Build the whole public site from small fixtures and check the output as a visitor would meet it."""

import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
import pytest
from test_live_site import SCOREBOARD, _tables

from ufc_analyzer import site
from ufc_analyzer.backtest import run_backtest
from ufc_analyzer.espn import parse_card
from ufc_analyzer.live import grade, make_picks, train_live

ASSETS = Path(__file__).resolve().parents[1] / "docs"  # images the build links to but does not write
BAD_TEXT = re.compile(r"\b(nan|NaN|None|undefined|NaT)\b|\$-")
PERCENT = re.compile(r"(?<![-\d.])(\d+(?:\.\d+)?)\s*%")


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.ids, self.tags, self.text = [], [], Counter(), []
        self.html_attrs, self.meta, self.title, self.no_alt = {}, set(), "", 0
        self._skip = self._in_title = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags[tag] += 1
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "html":
            self.html_attrs = a
        if tag == "meta" and a.get("name"):
            self.meta.add(a["name"])
        if tag == "img" and "alt" not in a:
            self.no_alt += 1
        for key in ("href", "src"):
            if a.get(key) is not None and tag != "meta":
                self.links.append(a[key])
        self._skip += tag in ("script", "style")
        self._in_title += tag == "title"

    def handle_endtag(self, tag):
        self._skip -= tag in ("script", "style") and self._skip > 0
        self._in_title -= tag == "title" and self._in_title > 0

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.text.append(data)


def _no_constants(name):
    raise ValueError(f"non-strict JSON constant {name}")


def problems(root: Path) -> list[str]:
    out, pages = [], {}
    for f in sorted(root.glob("*.html")):
        pages[f.name] = p = Page()
        p.feed(f.read_text(encoding="utf-8"))
    for f in root.rglob("*.json"):
        try:
            json.loads(f.read_text(encoding="utf-8"), parse_constant=_no_constants)
        except ValueError as e:
            out.append(f"{f.name}: {e}")
    for name, p in pages.items():
        text = " ".join(" ".join(p.text).split())
        if p.tags["h1"] != 1:
            out.append(f"{name}: {p.tags['h1']} h1")
        if not p.title.strip():
            out.append(f"{name}: no title")
        if not p.html_attrs.get("lang"):
            out.append(f"{name}: no lang")
        if "viewport" not in p.meta:
            out.append(f"{name}: no viewport")
        out += [f"{name}: duplicate id {i}" for i, n in Counter(p.ids).items() if n > 1]
        if p.no_alt:
            out.append(f"{name}: {p.no_alt} img without alt")
        out += [
            f"{name}: visible {m.group(0)!r}: ...{text[max(0, m.start() - 30) : m.end() + 30]}"
            for m in BAD_TEXT.finditer(text)
        ]
        out += [
            f"{name}: percentage {m.group(0)}"
            for m in PERCENT.finditer(text)
            if not 0 <= float(m.group(1)) <= 100
        ]
        for link in p.links:
            u = urlsplit(link)
            if u.scheme or u.netloc or link.startswith(("//", "mailto:")):
                continue
            target = name if not u.path else u.path
            dest = root / unquote(target)
            if not (dest.exists() or (ASSETS / unquote(target)).exists()):
                out.append(f"{name}: {link} does not resolve")
            elif u.fragment and dest.suffix == ".html":
                ids = pages[dest.name].ids if dest.name in pages else []
                if unquote(u.fragment) not in ids:
                    out.append(f"{name}: {link} has no target")
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("site")
    tables = _tables()
    bt = run_backtest(tables, first_year=2008)
    lm = train_live(tables)
    card = parse_card(SCOREBOARD).assign(ml_1=np.nan, ml_2=np.nan)
    now = pd.Timestamp("2030-01-05T20:00Z")
    log = grade(make_picks(card, lm, now), tables["fights"], now)
    site.build(out, tables, bt, lm, log, now)
    return out


def test_built_site_is_internally_consistent(built):
    assert problems(built) == []


def test_checker_catches_defects(tmp_path):
    (tmp_path / "a.html").write_text(
        '<html><head><title>t</title></head><body><h1>x</h1><h1>y</h1><a href="b.html#nope">b</a>'
        '<a href="gone.html">g</a><p id="q">nan 120% $-</p><p id="q"></p><img src="a.html"></body></html>'
    )
    (tmp_path / "b.html").write_text("<html lang=en><body></body></html>")
    (tmp_path / "x.json").write_text('{"a": NaN}')
    found = " | ".join(problems(tmp_path))
    for expect in (
        "2 h1",
        "no lang",
        "no viewport",
        "duplicate id q",
        "without alt",
        "'nan'",
        "$-",
        "120%",
        "gone.html does not resolve",
        "b.html#nope has no target",
        "NaN",
        "b.html: 0 h1",
        "b.html: no title",
    ):
        assert expect in found, expect
