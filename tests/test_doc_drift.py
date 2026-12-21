"""Fail when the docs describe keys, versions, scripts or flags the code no longer has."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "INPLAY.md", *sorted((ROOT / "docs").glob("*.md"))]
INPLAY, DEMO, DATASET, LICENSES = (
    ROOT / p for p in ("INPLAY.md", "docs/DEMO.md", "docs/DATASET.md", "docs/LICENSES.md")
)

# Which page a section's bold single-character keys belong to, by (doc, heading prefix).
KEY_SECTIONS = {
    (INPLAY.name, "Feedback and video pilot"): "ringside",
    (INPLAY.name, "Fight vision"): "contact",
    (INPLAY.name, "Labeling"): "contact",
    (DEMO.name, "1."): "ringside",
    (DEMO.name, "2."): "ringside",
    (DEMO.name, "3."): "ringside",
    (DEMO.name, "4."): "contact",
}
BOLD_KEY = re.compile(r"\*\*([A-Za-z0-9])\*\*")


def rel(path):
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path.name


def documented_keys(path, name=None):
    """{page: {key: 'doc:line'}} for bold single keys in the sections listed in KEY_SECTIONS."""
    found = {"ringside": {}, "contact": {}}
    page = None
    for n, line in enumerate(path.read_text().splitlines(), 1):
        heading = re.match(r"#+\s+(.*)", line)
        if heading:
            page = next(
                (
                    p
                    for (d, h), p in KEY_SECTIONS.items()
                    if d == (name or path.name) and heading[1].startswith(h)
                ),
                None,
            )
        elif page:
            for key in BOLD_KEY.findall(line):
                found[page].setdefault(key.lower(), f"{rel(path)}:{n}")
    return found


def page_keys():
    ringside = (ROOT / "dashboard/ringside.html").read_text()
    js = (ROOT / "dashboard/ringside.js").read_text()
    commands = js.split("const commands={", 1)[1].split("\n};", 1)[0]
    contact = (ROOT / "dashboard/contact.html").read_text()
    contact_keys = {
        k
        for block in re.findall(r"const (?:POS|CTL|ATK|SUB) = \{(.*?)\}", contact)
        for k in re.findall(r"(\w):", block)
    }
    acts = contact.split("const acts = {", 1)[1].split("};", 1)[0]
    contact_keys |= set(re.findall(r"(?<![\w.\"])([a-z]):\s", acts))
    return {
        "ringside": set(re.findall(r'data-key="(\w)"', ringside))
        | set(re.findall(r"^\s{2}(\w)[(:]", commands, re.MULTILINE)),
        "contact": contact_keys,
    }


def key_errors(docs):
    pages, errors = page_keys(), []
    documented = {"ringside": {}, "contact": {}}
    for path in docs:
        for page, keys in documented_keys(path).items():
            documented[page].update({k: v for k, v in keys.items() if k not in documented[page]})
    for page, keys in documented.items():
        errors += [
            f"{where}: documents key {k.upper()} but the {page} page has no handler for it"
            for k, where in keys.items()
            if k not in pages[page]
        ]
    errors += [
        f"dashboard/contact.html handles key {k.upper()} but no labeler doc section mentions it"
        for k in sorted(pages["contact"] - set(documented["contact"]))
    ]
    return errors


def tracker_errors(doc):
    code = int(
        re.search(
            r"^TRACKER_VERSION\s*=\s*(\d+)",
            (ROOT / "ufc_analyzer/vision/pipeline.py").read_text(),
            re.MULTILINE,
        )[1]
    )
    errors = []
    for n, line in enumerate(doc.read_text().splitlines(), 1):
        if "TRACKER_VERSION" in line:
            quoted = re.search(
                r"\d+", re.sub(r"`[^`]*`", " ", line)
            )  # numbers inside code spans are not the version
            if quoted and int(quoted[0]) != code:
                errors.append(f"{rel(doc)}:{n}: says TRACKER_VERSION is {quoted[0]}, pipeline.py has {code}")
    return errors


def ruff_errors(doc):
    pinned = {
        m[1]
        for p in [*(ROOT / ".github/workflows").glob("*.yml"), ROOT / "pyproject.toml"]
        for m in re.finditer(r"ruff\s*[=~]=\s*([\d.]+)", p.read_text())
    }
    if not pinned:
        return None
    errors = []
    for n, line in enumerate(doc.read_text().splitlines(), 1):
        m = re.match(r"\|[^|]*\|\s*ruff\s*\|\s*([\d.]+)", line)
        if m and m[1] not in pinned:
            errors.append(f"{rel(doc)}:{n}: lists ruff {m[1]}, pinned version is {', '.join(sorted(pinned))}")
    return errors


SCRIPT = re.compile(r"scripts/(\w+)\.py|-m scripts\.(\w+)")
FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")


def defines(source, flag):
    if f'"{flag}"' in source or f"'{flag}'" in source:
        return True
    # shortcut: flags built as "--" + name in a loop are matched by the bare quoted name.
    return '"--" +' in source and f'"{flag[2:]}"' in source


def script_errors(docs):
    errors = []
    for path in docs:
        text = re.sub(r"\\\n\s*", " ", path.read_text())  # join shell line continuations
        for n, line in enumerate(text.splitlines(), 1):
            mentions = list(SCRIPT.finditer(line))
            for i, m in enumerate(mentions):
                name = m[1] or m[2]
                script = ROOT / "scripts" / f"{name}.py"
                if not script.exists():
                    errors.append(f"{rel(path)}:{n}: mentions scripts/{name}.py, which does not exist")
                    continue
                end = mentions[i + 1].start() if i + 1 < len(mentions) else len(line)
                segment = re.split(r"&&|\||;|`", line[m.end() : end])[0]
                source = script.read_text()
                errors += [
                    f"{rel(path)}:{n}: shows {flag} for {name}.py, but its source never defines it"
                    for flag in FLAG.findall(segment)
                    if flag != "--help" and not defines(source, flag)
                ]
    return errors


def report_errors(readme):
    """README figures that come from reports/*.json must match the committed reports."""
    text = readme.read_text()
    live = json.loads((ROOT / "reports/live_eval.json").read_text())
    back = json.loads((ROOT / "reports/ufc_backtest.json").read_text())
    n, wins = live["n"], round(live["model"]["accuracy"] * live["n"])
    expected = {
        f"{n} decided fights from one card ({wins}–{n - wins}, model log loss "
        f"{live['model']['log_loss']:.3f} against {live['vs_market_at_prediction']['benchmark']['log_loss']:.3f}": "live eval",
        f"{back['matched']['fights']:,} decisive fights with odds": "matched fights",
        f"({back['all']['fights']:,} fights, {back['all']['events']} events;": "all fights",
    }
    errors = [
        f"{rel(readme)}: expected {s!r} ({what} in reports/*.json)"
        for s, what in expected.items()
        if s not in text
    ]
    if live["events"] != 1:
        errors.append("reports/live_eval.json has more than one event but README says 'from one card'")
    return errors


def test_readme_figures_match_reports():
    assert not (errors := report_errors(ROOT / "README.md")), "\n" + "\n".join(errors)


def test_report_check_catches_a_stale_figure(tmp_path):
    copy = edited(
        tmp_path, ROOT / "README.md", "3,905 decisive fights with odds", "3,900 decisive fights with odds"
    )
    assert any("matched fights" in e for e in report_errors(copy))


def test_documented_keys_exist_on_pages():
    assert not (errors := key_errors(DOCS)), "\n" + "\n".join(errors)


def test_tracker_version_in_dataset_doc():
    assert not (errors := tracker_errors(DATASET) + tracker_errors(INPLAY)), "\n" + "\n".join(errors)


def test_blind_repeat_gap_in_docs():
    from scripts.ufc_feedback import BLIND_GAP

    for doc in (INPLAY, DATASET):
        assert f"at least {BLIND_GAP} answers" in doc.read_text(), (
            f"{doc.name} states a stale blind-repeat gap"
        )


def test_ruff_version_in_licenses_doc():
    errors = ruff_errors(LICENSES)
    if errors is None:
        pytest.skip("ruff is not pinned in the workflows or pyproject")
    assert not errors, "\n" + "\n".join(errors)


def test_scripts_and_flags_in_docs_exist():
    assert not (errors := script_errors(DOCS)), "\n" + "\n".join(errors)


# Each check must catch drift: edit a copy of the doc in tmp and expect a message naming the line.
def edited(tmp_path, source, old, new):
    text = source.read_text()
    assert old in text, f"{old!r} no longer in {source.name}; update this drift test"
    copy = tmp_path / source.name
    copy.write_text(text.replace(old, new, 1))
    return copy


def test_key_check_catches_a_missing_key(tmp_path):
    copy = edited(tmp_path, INPLAY, "Press **U** at the onset", "Press **K** at the onset")
    assert any("INPLAY.md:" in e and "key K" in e for e in key_errors([copy]))


def test_key_check_catches_an_undocumented_labeler_key(tmp_path):
    copy = tmp_path / "INPLAY.md"
    copy.write_text(re.sub(r"\*\*R\*\* replays, ", "", INPLAY.read_text()))
    assert any("key R" in e for e in key_errors([copy]))


def test_tracker_check_catches_a_stale_version(tmp_path):
    from ufc_analyzer.vision.pipeline import TRACKER_VERSION

    copy = edited(tmp_path, DATASET, f"{TRACKER_VERSION} now", "7 now")
    assert any("DATASET.md:" in e and "is 7" in e for e in tracker_errors(copy))


def test_ruff_check_catches_a_stale_version(tmp_path, monkeypatch):
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **k: (
            "ruff==1.2.3" if self.suffix in (".yml", ".toml") else Path.read_bytes(self).decode()
        ),
    )
    copy = edited(tmp_path, LICENSES, "| ruff | 0.17.8 |", "| ruff | 0.1.0 |")
    assert any("LICENSES.md" in e and "0.1.0" in e for e in ruff_errors(copy))


def test_script_check_catches_missing_script_and_flag(tmp_path):
    ghost = edited(tmp_path, INPLAY, "scripts/ufc_ringside.py --open", "scripts/ufc_ghost.py --open")
    assert any("ufc_ghost.py" in e and "does not exist" in e for e in script_errors([ghost]))
    flag = edited(tmp_path, INPLAY, "scripts/ufc_ringside.py --open", "scripts/ufc_ringside.py --nonsense")
    assert any("--nonsense" in e and "ufc_ringside.py" in e for e in script_errors([flag]))
