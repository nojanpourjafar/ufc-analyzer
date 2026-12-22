"""Re-run every report writer from a clean checkout of HEAD and compare with the saved reports.

    python -m scripts.ufc_reproduce [--out data/reproduction.json]
    python -m scripts.ufc_reproduce --only fight_state  # writes data/reproduction.fight_state.json

A temporary git worktree of HEAD gets a data/ folder of symlinks to the real inputs (folders a writer
overwrites are copied). Real data/ is never written except the record itself. Floats must agree to 1e-9
(relative or absolute): every writer here is deterministic and seeded. Counts and strings must match exactly.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parent.parent
TOL = 1e-9

# inputs: paths under data/ that must exist; copied: written by the writer, so copied not linked
REPORTS = {
    "fight_state": {
        "cmd": ["-m", "scripts.ufc_fight_state", "--out", "{tmp}/fight_state_report.json"],
        "saved": "fight_state_report.json",
        "fresh": "{tmp}/fight_state_report.json",
        "inputs": ["fight_state_report.json", "archive.sqlite"],
        "copied": ["inround_weights.json"],
        "seed": "np.random.default_rng(0) for the bootstrap; ridge fit is closed-form",
    },
    "danger": {
        "cmd": ["-m", "scripts.ufc_danger"],
        "saved": "danger/report.json",
        "fresh": "data/danger/report.json",
        "inputs": ["danger/report.json", "danger/windows.jsonl"],
        "copied": ["danger"],
        "seed": "seed=0 in danger.g3 bootstrap",
    },
    "position": {
        "cmd": ["-m", "scripts.ufc_train_position"],
        "saved": "models/position/*/report.json",
        "fresh": "data/models/position/*/report.json",
        "inputs": ["labels/contact.jsonl", "models/position/*/report.json"],
        "copied": ["models/position", "labels"],  # training writes label backups
        "seed": "20261218 (ufc_train_position.SEED)",
    },
}


def numbers(x, path=""):
    """Flatten JSON to {path: leaf}."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out |= numbers(v, f"{path}/{k}")
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out |= numbers(v, f"{path}[{i}]")
        return out
    return {path: x}


def is_float(v):
    return isinstance(v, float)


def compare(saved, fresh):
    a, b = numbers(saved), numbers(fresh)
    bad = []
    for k in sorted(a.keys() | b.keys()):
        if k not in a or k not in b:
            bad.append({"field": k, "saved": a.get(k, "<absent>"), "rerun": b.get(k, "<absent>")})
            continue
        x, y = a[k], b[k]
        if is_float(x) or is_float(y):
            same = (
                isinstance(x, (int, float))
                and isinstance(y, (int, float))
                and not isinstance(x, bool)
                and not isinstance(y, bool)
                and (x == y or math.isclose(x, y, rel_tol=TOL, abs_tol=TOL))
            )
        else:
            same = x == y and type(x) is type(y)
        if not same:
            bad.append({"field": k, "saved": x, "rerun": y})
    return {"fields": len(a | b), "mismatches": len(bad), "mismatched": bad[:50]}


def find(root, pattern):
    hits = sorted(Path(root).glob(pattern), key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


def link_data(real, tree, copied):
    """tree/data mirrors real data/: symlinks, except what a writer overwrites, which is copied."""
    tree.mkdir()
    for p in real.iterdir():
        keep = [c for c in copied if c == p.name or c.startswith(p.name + "/")]
        if not keep:
            (tree / p.name).symlink_to(p)
        elif p.is_file():
            shutil.copy2(p, tree / p.name)
        elif keep == [p.name]:
            # Danger's relative publication links must point to the copied generation.
            shutil.copytree(p, tree / p.name, symlinks=p.name == "danger")
        else:  # a folder with one copied child: link its other children
            link_data(p, tree / p.name, [c[len(p.name) + 1 :] for c in keep])


def run_one(spec, real_data, work, sha, py, ran_by):
    base = {"commit": sha, "seed": spec["seed"], "ran_by": ran_by}
    command = "python " + " ".join(a.replace("{tmp}", "<tmp>") for a in spec["cmd"])
    missing = [i for i in spec["inputs"] if find(real_data, i) is None]
    if missing:
        return base | {"command": command, "status": "inputs missing", "missing": missing}
    saved_path = find(real_data, spec["saved"])
    tree = work / "tree"
    shutil.rmtree(tree / "data", ignore_errors=True)
    link_data(real_data, tree / "data", spec["copied"])
    cmd = [py, *[a.replace("{tmp}", str(work)) for a in spec["cmd"]]]
    proc = subprocess.run(cmd, cwd=tree, capture_output=True, text=True, check=False)
    fresh = spec["fresh"].replace("{tmp}", str(work))
    fresh_path = Path(fresh) if fresh.startswith("/") else find(tree, fresh)
    if proc.returncode or fresh_path is None or not fresh_path.exists():
        return base | {
            "command": command,
            "status": "rerun failed",
            "exit": proc.returncode,
            "stderr_tail": proc.stderr[-1500:],
        }
    result = compare(json.loads(saved_path.read_text()), json.loads(fresh_path.read_text()))
    status = "match" if not result["mismatches"] else "mismatch"
    return base | {"command": command, "status": status, "tolerance": TOL, "saved": str(saved_path), **result}


def verdict(reports, specs=REPORTS):
    if not isinstance(reports, dict) or not reports:
        return "inconclusive"
    states = [r.get("status") if isinstance(r, dict) else None for r in reports.values()]
    if any(s in ("mismatch", "rerun failed") for s in states):
        return "fail"
    return "pass" if reports.keys() == specs.keys() and all(s == "match" for s in states) else "inconclusive"


def author(repo):
    out = subprocess.run(
        ["git", "log", "-1", "--format=%an"], cwd=repo, capture_output=True, text=True, check=False
    )
    return out.stdout.strip()


def reproduce(repo=REPO, data=None, only=None, py=sys.executable, specs=REPORTS, ran_by=None):
    repo = Path(repo)
    real_data = Path(data) if data else repo / "data"
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    work = Path(tempfile.mkdtemp(prefix="ufc-repro-"))
    tree = work / "tree"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(tree), "HEAD"], cwd=repo, check=True, capture_output=True
    )
    try:
        reports = {
            n: run_one(s, real_data, work, sha, py, ran_by or "unattested")
            for n, s in specs.items()
            if only in (None, n)
        }
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(tree)], cwd=repo, capture_output=True, check=False
        )
        shutil.rmtree(work, ignore_errors=True)
    v = verdict(reports, specs)
    # a pass needs a named runner who is not the commit author
    if v == "pass" and (not ran_by or ran_by.strip().lower() == author(repo).lower()):
        v = "inconclusive"
    note = "; ".join(
        f"{n}: {r['status']}" + (f" ({r['mismatches']}/{r['fields']} fields differ)" if "fields" in r else "")
        for n, r in reports.items()
    )
    return {
        "verdict": v,
        "note": f"Re-run from a clean checkout of {sha[:8]} by {ran_by or 'nobody named'}. {note}",
        "commit": sha,
        "ran_by": ran_by,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reports": reports,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ran-by", help="name of the person who ran this; must differ from the commit author")
    ap.add_argument("--only", choices=list(REPORTS))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    global_path = REPO / "data" / "reproduction.json"
    out = args.out or global_path
    if args.only:
        out = args.out or global_path.with_name(f"reproduction.{args.only}.json")
        if out.resolve() == global_path.resolve():
            ap.error("--only cannot overwrite the global reproduction record")
    record = reproduce(only=args.only, ran_by=args.ran_by)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        tmp = Path(staging) / out.name
        tmp.write_text(json.dumps(record, indent=1, default=str) + "\n")
        tmp.replace(out)
    print(record["verdict"], "-", record["note"])
    return 0 if record["verdict"] != "fail" else 1


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors

    with cli_errors(subprocess.CalledProcessError):
        sys.exit(main())
