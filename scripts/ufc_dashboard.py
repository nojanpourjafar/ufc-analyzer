"""Build a self-contained offline dashboard. Open data/dashboard.html locally."""

import argparse
import json
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.ufc_cli import cli_errors, staged_files

ROOT = Path(__file__).resolve().parents[1]


def build(root=ROOT):
    assets = root / "dashboard"
    data = root / "data"
    data.mkdir(exist_ok=True)

    def read(path, default):
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

    rows = read(data / "rounds.json", None)
    if rows is None:
        rows = read(assets / "forecasts.json", [])
    # Results are excluded. Reveal only the available forecast at each playback step.
    fields = ("date", "event", "a", "b", "n", "total", "prob", "finish_mass")
    snapshot = read(data / "snapshot.json", {}) or {}
    quote_fields = (
        "ticker",
        "status",
        "yes_bid_dollars",
        "yes_ask_dollars",
        "updated_time",
        "received",
        "request_ms",
    )
    payload = {
        "snapshot": {key: snapshot.get(key) for key in quote_fields} if snapshot else {},
        "rows": [{key: row.get(key) for key in fields} for row in rows],
        "report": read(root / "inplay_report.json", {}).get("2026", {}),
        "scenarios": read(data / "scenarios.json", {}),
    }
    page = (assets / "index.html").read_text(encoding="utf-8")
    for key, file in (("STYLE", "style.css"), ("SCRIPT", "app.js")):
        page = page.replace(f"/*{key}*/", (assets / file).read_text(encoding="utf-8"))
    page = page.replace("/*PAYLOAD*/", json.dumps(payload, allow_nan=False).replace("<", r"\u003c"))
    dest = data / "dashboard.html"
    with staged_files(data) as staging:
        (staging / dest.name).write_text(page, encoding="utf-8")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", action="store_true", help="Open the result in the default browser")
    args = parser.parse_args()
    with cli_errors(TypeError, AttributeError):
        target = build()
        print(target)
        if args.open:
            webbrowser.open(target.as_uri())
