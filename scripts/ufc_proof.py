"""Local accuracy page built only from saved report files.

    python -m scripts.ufc_proof              # serve on 127.0.0.1:8770
    python -m scripts.ufc_proof --static     # write a copy to data/proof/

Every number comes from a report JSON under data/. A missing report is "not run yet", never zero.
"""

import argparse
import json
import shutil
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.http_guard import refuse, refused
from scripts.ufc_cli import cli_errors, staged_files
from scripts.ufc_reproduce import verdict
from ufc_analyzer.vision import agreement, gates
from ufc_analyzer.vision.danger import HORIZON
from ufc_analyzer.vision.danger import MINIMUMS as DANGER
from ufc_analyzer.vision.gates import IDENTITY, MINIMUMS, THRESHOLDS

ROOT = Path(__file__).resolve().parents[1]
DATA, UI = ROOT / "data", ROOT / "dashboard"
CONTAINMENT = Path(gates.__file__).with_name("containment.json")
PAGE = ("proof.html", "proof.css", "proof.js")
SUBGROUPS = ("stance", "weight class", "sex", "skin tone", "shorts contrast", "camera angle")
DOES_NOT_SHOW = (
    "That the model beats the market: Kalshi's midpoint scored better, and the paper strategy lost money.",
    "Anything about 2027 fights: that holdout is sealed.",
    "Results on new cameras, lighting or broadcasts: a pass covers the pilot fights only.",
    "Live performance: nothing here measures delay, dropped feeds or a full fight run.",
    "That video helps win chances: video counts only once it improves unseen fights (G4).",
    "Any gate marked not yet, inconclusive or too few samples: those numbers do not exist.",
)


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def newest_position(data):
    found = sorted(Path(data).glob("models/position/*/report.json"), key=lambda p: p.stat().st_mtime)
    pilot = Path(data) / "models" / "position" / "pilot.json"
    if not found or (pilot.exists() and pilot.stat().st_mtime >= found[-1].stat().st_mtime):
        return None
    return read(found[-1])


def gate(id_, title, status, why, blocks=()):
    return {"id": id_, "title": title, "status": status, "why": why, "blocks": list(blocks)}


def table(title, head, rows):
    return {"type": "table", "title": title, "head": head, "rows": rows}


def ci(v):
    return f"{v[0]:.3f} to {v[1]:.3f}" if isinstance(v, (list, tuple)) and len(v) == 2 else "not reported"


def worst(verdicts):
    """failed beats inconclusive beats passed; any None means not computed."""
    if "failed" in verdicts:
        return "failed"
    if None in verdicts or "inconclusive" in verdicts:
        return "inconclusive"
    return "passed"


def holdout_status(protocols, verdicts):
    if not {"fight", "fighter"} <= protocols.keys():
        verdicts.append(None)
    return worst(verdicts)


def holdout_blocks(report):
    blocks, names = [], {"fight": "Leave one fight out", "fighter": "Hold out every fight sharing a fighter"}
    for key, name in names.items():
        p = report["protocols"].get(key)
        if not p:
            blocks.append({"type": "text", "text": f"{name}: not run yet"})
            continue
        c = p["control"]
        blocks.append(
            table(
                name,
                ["Measure", "Value", "Needed", "95% fight interval"],
                [
                    [
                        "Position macro-F1",
                        p["position_macro_f1"],
                        f">= {THRESHOLDS['f1']}",
                        ci(p.get("position_macro_f1_ci")),
                    ],
                    [
                        "Control accuracy",
                        c["accuracy"],
                        f">= {THRESHOLDS['control_accuracy']}",
                        "not reported",
                    ],
                    ["Control coverage", c["coverage"], f">= {THRESHOLDS['coverage']}", "not reported"],
                    [
                        "Joint position + control",
                        c["joint"],
                        f">= {THRESHOLDS['joint']}",
                        ci(p.get("joint_ci")),
                    ],
                    ["Windows scored", p["n"], f">= {MINIMUMS['audit_contacts']}", ""],
                ],
            )
        )
        rows = [
            [f, v["n"], v["position_macro_f1"], v["control"]["accuracy"], v["control"]["joint"]]
            for f, v in p["per_fight"].items()
        ]
        blocks.append(
            table(f"{name}: every fight", ["Fight", "Windows", "Position F1", "Control acc.", "Joint"], rows)
        )
    return blocks


def subgroup_block(report):
    given = (report or {}).get("subgroups") or {}
    rows = []
    for name in SUBGROUPS:
        groups = given.get(name)
        if not groups:
            rows.append([name, "not reported yet", "", ""])
            continue
        for label, g in groups.items():
            few = g.get("n", 0) < MINIMUMS["class_windows"] or g.get("fights", 0) < MINIMUMS["class_fights"]
            rows.append(
                [
                    name,
                    label,
                    g.get("n", 0),
                    "too few samples" if few else g.get("position_macro_f1", "not reported"),
                ]
            )
    return table(
        "Subgroups (need 30 windows over 3 fights)", ["Subgroup", "Group", "Windows", "Position F1"], rows
    )


def extras(report, data):
    """Containment is measured, not gated; the pilot counts say what is still missing (audit windows only)."""
    c = (report or {}).get("containment_measured") or read(CONTAINMENT)
    out = []
    if c:
        out.append(
            table(
                "Contact region containment (measured, not gated)",
                ["Contained", "Of", "Share", "False regions", "Of apart"],
                [[c["hits"], c["of"], c["share"], c["false_regions"], c["of_apart"]]],
            )
        )
    pilot = report or read(Path(data) / "models" / "position" / "pilot.json")
    if pilot:
        out.append(
            table(
                "Pilot minimums (audit windows only)",
                ["Still missing"],
                [[m] for m in pilot.get("missing_minimums") or ["none"]],
            )
        )
    return out


def g1(report, data=DATA):
    if not report or "protocols" not in report:
        return gate(
            "G1",
            "Tracking and position in contact",
            "not yet",
            "No position report: the pilot minimums are not met.",
            extras(report, data),
        )
    verdicts = []
    for p in report["protocols"].values():
        checks = p["g1_contact"]
        verdicts += [None if v is None else ("passed" if v else "failed") for v in checks.values()]
    ident = report.get("g1_identity")
    ident = ident if isinstance(ident, dict) else {"verdict": "unresolved", "note": ident}
    verdicts.append({"pass": "passed", "fail": "failed"}.get(ident["verdict"]))
    blocks = [
        table(
            "Identity at contact exits",
            ["Exits", "Needed", "Swaps", "Allowed", "Lost", "Allowed", "Verdict"],
            [
                [
                    ident.get("exits", "not run yet"),
                    IDENTITY["exits"],
                    ident.get("swaps", ""),
                    IDENTITY["swaps"],
                    ident.get("lost", ""),
                    IDENTITY["lost"],
                    ident["verdict"],
                ]
            ],
        ),
        *holdout_blocks(report),
        subgroup_block(report),
        *extras(report, data),
    ]
    status = holdout_status(report["protocols"], verdicts)
    return gate(
        "G1",
        "Tracking and position in contact",
        status,
        f"{report.get('usable', 0)} usable labeled windows.",
        blocks,
    )


def g2(report):
    if not report or "protocols" not in report:
        return gate("G2", "Each position beats a simple baseline", "not yet", "No position report yet.")
    rows, verdicts = [], []
    supported = report.get("supported_classes")
    if supported is None:
        supported = sorted({cls for p in report["protocols"].values() for cls in p.get("g2", {})})
    for proto, p in report["protocols"].items():
        scores = p.get("g2", {})
        if proto in ("fight", "fighter") and scores.keys() != set(supported):
            verdicts.append(None)
        for cls, v in scores.items():
            rows.append([proto, cls, v["best_baseline"], v["delta_f1"], ci(v["ci"]), v["verdict"]])
            verdicts.append({"pass": "passed", "below margin": "failed"}.get(v["verdict"], "inconclusive"))
    if not rows:
        return gate(
            "G2",
            "Each position beats a simple baseline",
            "inconclusive",
            "No class has enough windows to score.",
        )
    block = table(
        f"Gain in F1 over the best baseline (needed: at least {THRESHOLDS['margin']} and an interval above 0)",
        ["Holdout", "Class", "Best baseline", "Gain", "95% fight interval", "Verdict"],
        rows,
    )
    return gate(
        "G2",
        "Each position beats a simple baseline",
        holdout_status(report["protocols"], verdicts),
        f"Supported classes: {', '.join(supported) or 'none'}.",
        [block],
    )


def g3(report):
    g = (report or {}).get("g3")
    title = "Submission danger"
    horizon = (report or {}).get("horizon")
    if (horizon is not None and horizon != HORIZON) or any(
        r.get("horizon", horizon) != HORIZON
        for r in (g or {}).values()
        if "horizon" in r or r.get("verdict") != "insufficient"
    ):
        return gate(
            "G3",
            title,
            "not yet",
            f"G3 requires a confirmed {HORIZON:g} s horizon. This run is not a gate result.",
        )
    if not g:
        return gate("G3", title, "not yet", "No danger report with scored windows.")
    blocks, verdicts = [], []
    for proto, r in g.items():
        if r.get("verdict") == "insufficient":
            blocks.append({"type": "text", "text": f"{proto}: too few samples. " + "; ".join(r["missing"])})
            verdicts.append(None)
            continue
        lost = any(v["delta_f1"] <= 0 for v in r["vs"].values())
        verdicts.append("passed" if r["verdict"] == "pass" else "failed" if lost else "inconclusive")
        rows = [
            [
                n,
                r[n]["f1"],
                r[n]["precision"],
                r[n]["recall"],
                r[n]["false_alarms_per_round"],
                r[n]["median_warning_s"] if r[n]["median_warning_s"] is not None else "none",
            ]
            for n in ("model", "constant", "position")
        ]
        blocks.append(
            table(
                f"{proto} holdout, {r['fights']} fights",
                ["Scorer", "F1", "Precision", "Recall", "False alarms / round", "Median warning (s)"],
                rows,
            )
        )
        blocks.append(
            table(
                "Model minus baseline F1 (interval must stay above 0)",
                ["Baseline", "Gain", "95% fight interval", "Verdict"],
                [[b, v["delta_f1"], ci(v["ci"]), v["verdict"]] for b, v in r["vs"].items()],
            )
        )
    status = holdout_status(g, verdicts)
    return gate(
        "G3",
        title,
        "not yet" if all(v is None for v in verdicts) else status,
        f"Minimum: {DANGER['attempts']} attempts over {DANGER['fights']} fights.",
        blocks,
    )


def calib(title, m):
    return {"type": "calib", "title": title, "bins": m["reliability"], "brier": m["brier"], "n": m["n"]}


def g4(report):
    title = "Video lowers the paired Brier score versus the round model"
    if not report:
        return gate("G4", title, "not yet", "No fight-state report.")
    state, base = report["state"], report["round_model"]
    video = report.get("ablation", {}).get("with_video")
    rows = [
        ["Round model, no video", base["n"], base["brier"], base["accuracy"]],
        ["Fight state", state["n"], state["brier"], state["accuracy"]],
        ["Elo only", report["elo_only"]["n"], report["elo_only"]["brier"], report["elo_only"]["accuracy"]],
    ]
    blocks = [
        table(
            f"Unseen fights: {report['split']['test_fights']} test fights",
            ["Model", "Forecasts (rounds, not fights)", "Brier (lower is better)", "Accuracy"],
            rows,
        ),
        calib("Fight-state calibration (informational only)", state),
    ]
    if isinstance(video, dict) and "paired_brier_ci" in video:
        lo, hi = video["paired_brier_ci"]
        status = "passed" if hi < 0 else "failed" if lo > 0 else "inconclusive"
        blocks.append(
            table(
                "Video minus round model, Brier",
                ["Gain", "95% fight interval"],
                [[video.get("paired_brier", ""), ci(video["paired_brier_ci"])]],
            )
        )
        return gate("G4", title, status, "Video ablation on the same fights.", blocks)
    return gate(
        "G4",
        title,
        "not yet",
        f"No video ablation: {video or 'not run yet'}. Without video the fight state equals the round model.",
        blocks,
    )


def g5(data):
    r = read(Path(data) / "reproduction.json")
    if not r:
        return gate("G5", "Numbers reproduced by someone else", "not yet", "No reproduction record.")
    v = r.get("verdict")
    if v == "pass":
        v = verdict(r.get("reports"))
    return gate(
        "G5",
        "Numbers reproduced by someone else",
        {"pass": "passed", "fail": "failed"}.get(v, "inconclusive"),
        r.get("note", ""),
    )


def market(data):
    s = read(Path(data) / "scenarios.json")
    row = ((s or {}).get("KXUFCFIGHT") or {}).get("15")
    if not row:
        return None
    trades = row.get("trades", [])
    return {
        "delay": 15,
        "model_brier": row["model"]["brier"],
        "market_brier": row["market"]["brier"],
        "n": row["model"]["n"],
        "net": row["net"],
        "debit": sum(t["cost"] for t in trades),
        "net_ci": row.get("net_ci"),
        "brier_gap": row["relative"]["brier"],
        "brier_gap_ci": row["relative"]["brier_ci"],
    }


def build(data=DATA):
    data = Path(data)
    position = newest_position(data)
    danger = read(data / "danger" / "report.json")
    fs = read(data / "fight_state_report.json")
    return {
        "market": market(data),
        "gates": [g1(position, data), g2(position), g3(danger), g4(fs), g5(data)],
        "consistency": agreement.consistency(agreement.read_rows(data / "labels" / "contact.jsonl")),
        "limits": list(DOES_NOT_SHOW),
    }


def script(data):
    return "window.PROOF=" + json.dumps(build(data)) + ";\n"


def write_static(out, data=DATA):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with staged_files(out) as staging:
        for f in PAGE:
            shutil.copy(UI / f, staging / f)
        (staging / "proof.data.js").write_text(script(data))
    return out


class Server(ThreadingHTTPServer):
    request_queue_size = 128  # the default of 5 resets a burst of simultaneous requests


def handler(data):
    class H(BaseHTTPRequestHandler):
        timeout = 30  # a stalled client is dropped, not held forever

        def end_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

        def do_GET(self):
            if refused(self.headers, self.server.server_port, False):
                return refuse(self)
            path = self.path.split("?")[0]
            if path == "/proof.data.js":
                body, kind = script(data).encode(), "text/javascript"
            elif path.lstrip("/") in PAGE or path == "/":
                name = "proof.html" if path == "/" else path.lstrip("/")
                body = (UI / name).read_bytes()
                kind = {"html": "text/html", "css": "text/css", "js": "text/javascript"}[
                    name.rsplit(".", 1)[1]
                ]
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--static",
        action="store_true",
        help="write data/proof/ (always that folder; --data selects the inputs) instead of serving",
    )
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args(argv)
    if args.static:
        print(f"wrote {write_static(DATA / 'proof', args.data)}")
        return 0
    server = Server(("127.0.0.1", args.port), handler(args.data))
    print(f"http://127.0.0.1:{server.server_port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    with cli_errors():
        sys.exit(main())
