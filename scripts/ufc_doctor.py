"""One-command health check (read-only, no video decoding): what works, what is stale, how to fix it.

python -m scripts.ufc_doctor [--json] [--data DIR]    (DIR also from UFC_DATA_DIR)

Exit code 1 only when a check FAILs.
"""

import argparse
import hashlib
import importlib
import json
import os
import re
import shutil
import socket
import sqlite3
import sys
import time
from pathlib import Path
from zipfile import BadZipFile

ROOT = Path(__file__).resolve().parent.parent
OK, WARN, FAIL = "OK", "WARN", "FAIL"
SERIES = {"winner": "KXUFCFIGHT", "method": "KXUFCMOV"}
PORTS = {8765: "contact labeler / ringside", 8770: "accuracy page", 8790: "demo server"}
MIN_FREE_GB = 10


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_python():
    v = sys.version_info
    if v < (3, 10):
        yield FAIL, "python", f"{v.major}.{v.minor} is too old", "install Python 3.10 or newer"
    else:
        yield OK, "python", f"{v.major}.{v.minor}.{v.micro}", ""


def check_extras():
    for extra, module in (("vision", "cv2"), ("vision", "onnxruntime"), ("charts", "matplotlib")):
        try:
            importlib.import_module(module)
            yield OK, f"extra {extra}", f"{module} importable", ""
        except ImportError:
            yield WARN, f"extra {extra}", f"{module} missing", f'pip install -e ".[{extra}]"'


def check_models(data):
    """Hashes come from the `data/models/<name>/` rows of docs/LICENSES.md."""
    licences = ROOT / "docs" / "LICENSES.md"
    recorded = {}
    if licences.is_file():
        for line in licences.read_text().splitlines():
            folder = re.search(r"`data/models/([\w.-]+)/`", line)
            digest = re.search(r"end2end\.onnx`\s+sha256\s+`([0-9a-f]{64})`", line)
            if folder and digest:
                recorded[folder.group(1)] = digest.group(1)
    for name, want in sorted(recorded.items()):
        path = data / "models" / name / "end2end.onnx"
        if not path.is_file():
            level = FAIL if name == "rtmo-s" else WARN  # rtmo-s is the default pose model
            yield (
                level,
                f"model {name}",
                "end2end.onnx missing",
                f"restore data/models/{name}/ (see docs/LICENSES.md)",
            )
        elif sha256(path) != want:
            yield (
                FAIL,
                f"model {name}",
                "sha256 differs from docs/LICENSES.md",
                f"re-download data/models/{name}/",
            )
        else:
            yield OK, f"model {name}", f"sha256 {want[:8]} matches", ""
    if not recorded:
        yield WARN, "models", "no recorded hashes found in docs/LICENSES.md", "check docs/LICENSES.md"
    if not (data / "models" / "position" / "pilot.json").is_file():
        yield (
            WARN,
            "position model",
            "data/models/position/pilot.json missing",
            "python -m scripts.ufc_train_position",
        )
    else:
        yield OK, "position model", "pilot.json present", ""


def check_archive(data):
    path = data / "archive.sqlite"
    if not path.is_file():
        yield FAIL, "archive", "data/archive.sqlite missing", "python -m scripts.ufc_catalog (see README)"
        return
    try:
        with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
            for kind, series in SERIES.items():
                (n,) = db.execute(
                    "select count(*) from markets where ticker like ?", (series + "-%",)
                ).fetchone()
                level = OK if n else FAIL
                yield level, f"archive {kind}", f"{n} {series} markets", "" if n else "rebuild the archive"
    except sqlite3.Error as exc:
        yield FAIL, "archive", f"unreadable: {exc}", "rebuild the archive"


def ident_of(boxes, live):
    """Which fight a cache belongs to, from the boxes and live spans it was keyed on (no video hashing)."""
    return json.dumps(boxes and [[float(v) for v in b] for b in boxes]), json.dumps(live)


def check_pose(data):
    index_path = data / "videos" / "index.json"
    if not index_path.is_file():
        yield (
            WARN,
            "pose caches",
            "data/videos/index.json missing, no fights indexed",
            "add footage and an index",
        )
        return
    try:
        fights = json.loads(index_path.read_text())
        import numpy as np

        from ufc_analyzer.vision.pipeline import TRACKER_VERSION
    except (ValueError, ImportError) as exc:
        yield WARN, "pose caches", f"cannot check: {exc}", "fix the index / install the vision extra"
        return
    seen = {}  # (boxes, live) -> newest tracker version found
    for path in (data / "pose").glob("*.npz"):
        try:
            with np.load(path, allow_pickle=False) as npz:
                key = json.loads(npz["key"].item())
            ident = ident_of(key[4], key[5])
            seen[ident] = max(seen.get(ident, -1), key[0])
        except (OSError, EOFError, BadZipFile, ValueError, KeyError, IndexError, TypeError):
            continue  # old-format or damaged cache: it simply does not count
    for item in fights:
        ident = ident_of(item.get("boxes"), item.get("live"))
        version, fight = seen.get(ident), item.get("fight_id")
        if version == TRACKER_VERSION:
            yield OK, f"pose {fight}", f"cache built for tracker v{TRACKER_VERSION}", ""
        else:
            have = "no cache" if version is None else f"cache is v{version}"
            fix = f"python scripts/ufc_fightvision.py cache {fight}"
            yield WARN, f"pose {fight}", f"{have}, need v{TRACKER_VERSION}", fix


def check_labels(data):
    path = data / "labels" / "contact.jsonl"
    if not path.is_file():
        yield WARN, "labels", "contact.jsonl missing", "python -m scripts.ufc_ringside --contact --open"
    else:
        try:
            from ufc_analyzer.vision import labels

            rows = labels.events(path)
            lines = sum(1 for line in path.read_bytes().splitlines() if line.strip())
            live = labels.live(path)
            bad = lines - len(rows)
            msg = f"{len(live)} live labels over {len({r['key'].split(':')[0] for r in live})} key groups"
            if bad:
                yield (
                    WARN,
                    "labels",
                    f"{msg}; {bad} corrupt line(s) skipped",
                    "inspect contact.jsonl (never edit while labeling)",
                )
            else:
                yield OK, "labels", msg, ""
        except (OSError, ValueError, KeyError, TypeError) as exc:
            yield FAIL, "labels", f"unreadable: {exc}", "restore from data/labels/backups/"
    audit = data / "labels" / "audit.json"
    try:
        json.loads(audit.read_text())
        yield OK, "audit.json", "present and parses", ""
    except FileNotFoundError:
        yield (
            WARN,
            "audit.json",
            "missing",
            "python -m scripts.ufc_train_position (freezes the audit windows)",
        )
    except ValueError:
        yield FAIL, "audit.json", "does not parse", "restore from data/labels/backups/"


def check_templates(data):
    if (data / "models" / "broadcast_templates.npz").is_file():
        yield OK, "score-bug templates", "present", ""
    else:
        yield (
            WARN,
            "score-bug templates",
            "missing: the graphic reader is off",
            "rebuild data/models/broadcast_templates.npz",
        )


def check_ports():
    for port, what in PORTS.items():
        with socket.socket() as s:
            s.settimeout(0.3)
            busy = s.connect_ex(("127.0.0.1", port)) == 0
        yield OK, f"port {port}", ("in use" if busy else "free") + f" ({what})", ""


def check_disk(data):
    free = shutil.disk_usage(data if data.exists() else ROOT).free / 1e9
    level = FAIL if free < 1 else WARN if free < MIN_FREE_GB else OK
    yield level, "disk", f"{free:.0f} GB free", "" if level == OK else "free up space"


def check_e2e(data):
    runs = sorted((data / "e2e").glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        yield WARN, "e2e evidence", "no run recorded", "python -m scripts.ufc_e2e"
    else:
        days = (time.time() - runs[-1].stat().st_mtime) / 86400
        yield OK, "e2e evidence", f"{len(runs)} run(s), newest {runs[-1].name} ({days:.1f} d old)", ""


def run(data):
    data = Path(data)
    results = []
    for check in (check_python, check_extras, check_ports):
        results += check()
    for check in (
        check_models,
        check_archive,
        check_pose,
        check_labels,
        check_templates,
        check_disk,
        check_e2e,
    ):
        results += check(data)
    return [dict(zip(("status", "check", "detail", "fix"), r)) for r in results]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only health check; exit 1 only on FAIL.")
    ap.add_argument("--json", action="store_true", help="print the results as JSON")
    ap.add_argument("--data", default=os.environ.get("UFC_DATA_DIR") or ROOT / "data", help="data directory")
    args = ap.parse_args(argv)
    rows = run(args.data)
    if args.json:
        print(json.dumps(rows, indent=1))
    else:
        for r in rows:
            print(
                f"{r['status']:<4}  {r['check']:<22} {r['detail']}" + (f"  -> {r['fix']}" if r["fix"] else "")
            )
        counts = {s: sum(r["status"] == s for r in rows) for s in (OK, WARN, FAIL)}
        print(f"{counts[OK]} OK, {counts[WARN]} WARN, {counts[FAIL]} FAIL")
    return int(any(r["status"] == FAIL for r in rows))


if __name__ == "__main__":
    sys.exit(main())
