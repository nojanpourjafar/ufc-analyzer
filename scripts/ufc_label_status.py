"""Where contact labeling stands and what to label next (read-only).

python -m scripts.ufc_label_status [--json] [--labels PATH] [--audit PATH]
"""

import argparse
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ufc_analyzer.vision import agreement, gates
from ufc_analyzer.vision.labels import filter_frozen_audit, survivors
from ufc_analyzer.vision.position_model import read_labels

ROOT = Path(__file__).resolve().parent.parent / "data" / "labels"
GAP = 600  # seconds of silence that end a labeling session
MIN_SAVES = 20  # fewer saves than this say nothing reliable about pace


def pace(path):
    """Median seconds between consecutive saves inside a session, plus session and save counts."""
    events = []
    for line in Path(path).read_text().splitlines() if Path(path).exists() else []:
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    events = [
        r for r in events if isinstance(r, dict) and ("undo" in r or "id" in r)
    ]  # malformed rows can't be undone
    stamps = []
    for row in survivors(events):
        if row.get("source") != "person":
            continue
        try:
            stamp = float(row.get("received"))
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(stamp):
            stamps.append(stamp)
    stamps.sort()
    gaps = [b - a for a, b in itertools.pairwise(stamps)]
    within = [g for g in gaps if g <= GAP]
    return {
        "saves": len(stamps),
        "sessions": 1 + sum(g > GAP for g in gaps) if stamps else 0,
        "median_seconds": statistics.median(within) if within else None,
    }


def fight_table(audit, rows):
    done = {r["key"]: r for r in rows if r["origin"] == "audit"}
    table = {}
    for w in audit["windows"]:
        t = table.setdefault(w["fight"], {"fight": w["fight"], "labeled": 0, "remaining": 0, "contacts": 0})
        if w["id"] in done:
            t["labeled"] += 1
            t["contacts"] += done[w["id"]]["position"] != "apart"
        else:
            t["remaining"] += 1
    return sorted(table.values(), key=lambda t: t["fight"])


def need_fights(table, rows, count, wanted):
    """Fights that still have audit windows and do not yet count toward `wanted`, most windows first."""
    p = gates.pilot_progress(rows)
    have = {r["fight"] for r in p["audit"] if wanted(r)}
    short = max(0, count - len(have))
    left = sorted(
        (t for t in table if t["fight"] not in have and t["remaining"]), key=lambda t: -t["remaining"]
    )
    return [t["fight"] for t in left[:short]], short


def exit_counts(path):
    from scripts.ufc_windows import load_all
    from ufc_analyzer.vision import dataset, exits

    plan = exits.exit_plan(load_all(dataset.INDEX)) if path.exists() and dataset.INDEX.exists() else {}
    rows, current = exits.snapshot(path, plan)
    legacy = sum(isinstance(r, dict) and not (r.keys() & {"key", "sha256", "tracker_version"}) for r in rows)
    return {
        "exits": len(current),
        "exit_minimum": gates.IDENTITY["exits"],
        "legacy_exits": legacy,
        "stale_exits": len(rows) - legacy - len(current),
    }


def status(labels, audit_path):
    audit = json.loads(Path(audit_path).read_text())
    if not isinstance(audit, dict):
        raise TypeError("expected a JSON object")
    for field in ("windows", "repeats"):
        if not isinstance(audit.get(field), list):
            raise TypeError(f"expected {field} to be an array")
    if not all(
        isinstance(w, dict) and isinstance(w.get("id"), str) and isinstance(w.get("fight"), str)
        for w in audit["windows"]
    ):
        raise TypeError("expected every window to be an object with a string id and fight")
    if not all(isinstance(r, str) for r in audit["repeats"]):
        raise TypeError("expected every repeat to be a window id")
    if not all("t0" in w and "t1" in w for w in audit["windows"]):
        raise TypeError("expected every window to have t0 and t1")
    rows = filter_frozen_audit(read_labels(labels, require_window=True), audit["windows"])
    p = gates.pilot_progress(rows)
    m = gates.MINIMUMS
    table = fight_table(audit, rows)
    labeled = sum(t["labeled"] for t in table)
    needed = {
        "contact": need_fights(table, rows, m["audit_fights"], lambda r: r["position"] != "apart"),
        "control": need_fights(
            table, rows, m["control_fights"], lambda r: gates.is_clear(r["position"], r["control"])
        ),
    }
    every = agreement.read_rows(labels)
    blind = sum(bool(r.get("blind")) or str(r["key"]).startswith("r:") for r in every)
    cons = agreement.consistency(every)
    pc = pace(labels)
    out = {
        **exit_counts(Path(labels).with_name("exits.json")),
        "contacts": p["contacts"],
        "contact_fights": p["contact_fights"],
        "clear": p["clear"],
        "clear_fights": p["clear_fights"],
        "minimums": m,
        "fights": table,
        "audit_labeled": labeled,
        "audit_total": len(audit["windows"]),
        "need_fights": {k: {"fights": v[0], "short": v[1]} for k, v in needed.items()},
        "repeats_done": blind,
        "repeats_total": len(audit["repeats"]),
        "consistency": cons,
        "pace": pc,
        "hours_left": None,
        "assumption": "contact and clear shares stay as observed in labeled audit windows; "
        "windows left to label are also capped by the audit windows remaining",
    }
    if p["contacts"] >= m["audit_contacts"] and p["clear"] >= m["clear_control"]:
        out["hours_left"] = 0.0
    elif pc["median_seconds"] and pc["saves"] >= MIN_SAVES and labeled and p["contacts"] and p["clear"]:
        windows = max(
            (m["audit_contacts"] - p["contacts"]) / (p["contacts"] / labeled),
            (m["clear_control"] - p["clear"]) / (p["clear"] / labeled),
            0,
        ) + max(0, out["repeats_total"] - blind)
        out["windows_left"] = round(windows)
        out["hours_left"] = windows * pc["median_seconds"] / 3600
    return out


def render(s):
    m = s["minimums"]
    k = s["consistency"]
    ctl, pos = k["control"], k["position"]
    nc, nl = s["need_fights"]["contact"], s["need_fights"]["control"]
    lines = [
        (
            f"Audit contacts {s['contacts']}/{m['audit_contacts']} over {s['contact_fights']}/{m['audit_fights']} fights; "
            f"clear control {s['clear']}/{m['clear_control']} over {s['clear_fights']}/{m['control_fights']} fights "
            f"({s['audit_labeled']}/{s['audit_total']} audit windows labeled)."
        ),
        f"Exit checks {s['exits']}/{s['exit_minimum']}.",
        "Fight       labeled  remaining  contacts",
        *(f"{t['fight']:<11}{t['labeled']:>7}{t['remaining']:>11}{t['contacts']:>10}" for t in s["fights"]),
        (
            f"Label next, to reach the fight minimums soonest: contacts {', '.join(nc['fights']) or 'none needed'}"
            f"; control {', '.join(nl['fights']) or 'none needed'}."
        ),
        f"Blind repeats {s['repeats_done']}/{s['repeats_total']}; "
        + (
            f"agreement position {pos['agreement']:.0%}, control {ctl['agreement']:.0%}"
            if pos["agreement"] is not None and ctl["agreement"] is not None
            else f"consistency not measurable yet (need {agreement.MIN_PAIRS} pairs, have {k['pairs']})"
        )
        + ".",
    ]
    pc = s["pace"]
    if not pc["median_seconds"] or pc["saves"] < MIN_SAVES:
        lines.append(f"Pace: not enough saves yet to measure ({pc['saves']} of {MIN_SAVES}).")
    else:
        lines.append(
            f"Pace: median {pc['median_seconds']:.0f}s per save over {pc['saves']} saves in {pc['sessions']} sessions."
        )
    if s["hours_left"] is None:
        lines.append("Hours left: cannot estimate until the pace is measured.")
    else:
        lines.append(
            f"About {s['hours_left']:.1f} h of labeling left to both minimums at that pace, "
            "assuming the contact share stays as observed."
        )
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--audit", default=ROOT / "audit.json")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if not Path(args.audit).exists():
        raise SystemExit(
            f"{args.audit} is missing: it is created when you first label footage "
            '(python -m scripts.ufc_ringside --contact --open, needs your own footage in data/videos/index.json; see INPLAY.md "Fight vision")'
        )
    try:
        s = status(args.labels or ROOT / "contact.jsonl", args.audit)
    except (TypeError, ValueError) as error:
        raise SystemExit(f"{args.audit} is not a valid audit file: {error}")
    if args.labels is not None and not args.labels.exists():
        raise SystemExit(f"Labels file is missing: {args.labels}")
    print(json.dumps(s, indent=1) if args.json else render(s))
    if s["legacy_exits"]:
        print(f"Skipped {s['legacy_exits']} unverified legacy exit checks.", file=sys.stderr)
    if s["stale_exits"]:
        raise SystemExit(
            f"Skipped {s['stale_exits']} stale or invalid exit checks. Rebuild missing caches with "
            "python -m scripts.ufc_fightvision cache FIGHT_ID and save a current check with "
            "python -m scripts.ufc_ringside --exits --open before training."
        )


if __name__ == "__main__":
    from scripts.ufc_cli import cli_errors

    with cli_errors():
        main()
