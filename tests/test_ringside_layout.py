"""Ringside layout guards: light theme tokens, phone touch targets, labels that start with their visible text."""

import re
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "dashboard"
CSS = (D / "ringside.css").read_text()
HTML = (D / "ringside.html").read_text()


def test_light_scheme_defined():
    assert re.search(r"prefers-color-scheme:\s*light\)\{body\{[^}]*--base:", CSS)


def test_phone_touch_targets():
    phone = CSS.split("@media(max-width:960px)")[1]
    for sel in ("button", "select", "input[type=file]", "summary"):
        assert sel in phone
    assert "min-height:44px" in phone


def test_aria_label_starts_with_visible_text():
    for label, text in re.findall(r'aria-label="([^"]+)">([^<]+)</button>', HTML):
        assert label.lower().startswith(text.strip().lower()), (label, text)
