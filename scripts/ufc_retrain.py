"""Rebuild stale tracks, retrain on labeled footage and write the static proof page."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from scripts import ufc_label_status, ufc_proof, ufc_windows
from ufc_analyzer.vision.dataset import INDEX, load_index
from ufc_analyzer.vision.pose import DEFAULT_MODEL


def command(name, *args):
    return [sys.executable, "-B", "-m", "scripts.ufc_" + name, *map(str, args)]


class Withheld(Exception):
    """A gate has no verdict and there is no new model to export."""


def run(cmd):
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode:
        if (
            result.returncode == 1
            and cmd == command("train_position")
            and "\nGate results withheld." in result.stdout
        ):
            raise Withheld(result.stdout.split("\nGate results withheld.", 1)[1])
        reason = (result.stderr or result.stdout).strip().splitlines()
        raise ValueError(reason[-1] if reason else f"exit {result.returncode}")
    return result.stdout.strip()


def label_counts(cmd):
    status = json.loads(run(cmd))
    if not status["audit_total"]:
        raise Withheld("empty frozen audit")
    return ufc_label_status.render(status).splitlines()[0]


def plan():
    labels = Path("data/labels")
    missing = [p.name for p in (labels / "audit.json", labels / "contact.jsonl") if not p.is_file()]
    try:
        counts = label_counts(command("label_status", "--json"))
    except (ValueError, Withheld) as error:
        counts = str(error)
    print("labels", counts, "missing " + ", ".join(missing) if missing else "")
    try:
        stale = [i["fight_id"] for i in load_index(INDEX) if ufc_windows.load_tracks(i) is None]
        print(
            "cache",
            "rebuild " + ", ".join(stale) if stale else "current",
            "" if DEFAULT_MODEL.is_file() else f"missing {DEFAULT_MODEL}",
        )
    except (OSError, ValueError, KeyError) as error:
        print("cache", error)
    print(
        "position",
        "G1/G2 fight and fighter holdouts",
        "" if (labels / "exits.json").is_file() else "missing exits.json",
    )
    print("windows", "export with new position folds")
    print(
        "danger",
        "G3 fight and fighter holdouts",
        "" if Path("data/archive.sqlite").is_file() else "missing archive.sqlite",
    )
    print("proof", "write data/proof/proof.html")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="inspect inputs and list steps without writing"
    )
    args = parser.parse_args(argv)
    if Path.cwd() != ROOT:
        parser.error(f"run from the project root: {ROOT}")
    if args.dry_run:
        plan()
        return 0

    step, cmd = "labels", command("label_status", "--json")
    try:
        print(step, label_counts(cmd), flush=True)

        step, cmd = "cache", command("retrain")
        items = load_index(INDEX)
        rebuilt = 0
        for item in items:
            cmd = command("fightvision", "cache", item["fight_id"])
            if ufc_windows.load_tracks(item) is None:
                run(cmd)
                rebuilt += 1
        print(step, f"{len(items) - rebuilt} current, {rebuilt} rebuilt", flush=True)

        step, cmd = "position", command("train_position")
        output = run(cmd)
        last = output.splitlines()[-1]
        if not last.startswith("wrote "):
            raise ValueError("trainer did not report a model directory")
        model = Path(last.removeprefix("wrote "))
        report = json.loads((model / "report.json").read_text())
        if not {"fight", "fighter"} <= report["protocols"].keys():
            raise Withheld("incomplete holdouts")
        print(
            step,
            "fight and fighter",
            "G1",
            ufc_proof.g1(report)["status"],
            "G2",
            ufc_proof.g2(report)["status"],
            model,
            flush=True,
        )

        step, cmd = "windows", command("windows", "--model", model)
        print(step, run(cmd).splitlines()[-1], flush=True)

        step, cmd = "danger", command("danger")
        run(cmd)
        report = json.loads(Path("data/danger/report.json").read_text())
        scores = report.get("g3", {})
        missing = [reason for p in scores.values() for reason in p.get("missing", [])]
        verdict = ufc_proof.g3(report)["status"]
        if missing or not {"fight", "fighter"} <= scores.keys() or verdict == "not yet":
            verdict = "WITHHELD " + (
                ", ".join(dict.fromkeys(missing)) or report.get("status", "incomplete holdouts")
            )
        print(step, "G3", verdict, "trained heads", ", ".join(report["trained_heads"]) or "none", flush=True)

        step, cmd = "proof", command("proof", "--static")
        run(cmd)
        print(step, "data/proof/proof.html")
        return 0
    except Withheld as error:
        print(step, "WITHHELD", " ".join(str(error).split()), "stopping before fold export")
        return 0
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        print(step, "FAILED", " ".join(str(error).splitlines()), "rerun:", shlex.join(cmd), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
