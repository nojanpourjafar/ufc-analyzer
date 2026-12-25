"""Publish a fixed historical sample. Never include labels, quotes, video or settlement data."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.ufc_cli import cli_errors, staged_files
from ufc_analyzer.layout import page
from ufc_analyzer.ringside_page import BODY, SCRIPTS

BOUTS = ("600057024/401836543", "600057025/401836550", "600058745/401863176")


def snapshot(key):
    from scripts.ufc_ringside import replay_fight

    fight = replay_fight(key.replace("/", "/competitions/"))
    if not fight.pbp:
        raise ValueError("Run train-all with archived ESPN plays before exporting")
    times = set(range(int(fight.start), int(fight.end), 5))
    times.update(
        t for t, kind, _ in fight.plays if fight.start <= t <= fight.end and kind.startswith("round ")
    )
    times.add(fight.end)
    frames = []
    for t in sorted(times):
        state = fight.state(t)
        frame = {k: state[k] for k in ("n", "seconds", "phase", "through", "stats")}
        frame["offset"] = t - fight.start
        frame["model"] = state["model"]["winner"]
        for k in ("p", "mass", "risk"):
            frame[k] = {name: round(value, 6) for name, value in state[k].items()}
        frames.append(frame)
    return {"names": fight.names, "day": fight.day, "total": fight.total, "frames": frames}


def paper_sentence(scenarios):
    """Paper result at the 15-second delay, the one the site's market comparison uses."""
    row = scenarios["KXUFCFIGHT"]["15"]
    staked = sum(t["cost"] for t in row["trades"])
    verb = "lost" if row["net"] < 0 else "made"
    return f"The paper simulation {verb} ${abs(row['net']):,.2f} on ${staked:,.2f} of hypothetical entries."


def training_section():
    report = json.loads(Path("inplay_report.json").read_text())
    clock = json.loads(Path("clock_report.json").read_text())
    pbp = json.loads(Path("data/pbp_report.json").read_text())
    paper = paper_sentence(json.loads(Path("data/scenarios.json").read_text()))
    folds = report["walk_forward"]
    rows = "".join(
        f"<tr><th scope='row'>{year}</th><td>{v['train_rows']:,}</td><td>{v['test_rows']:,}</td>"
        f"<td>{v['brier']['1']:.4f}</td></tr>"
        for year, v in reversed(folds.items())
    )
    first = report["2026"]["1"]
    return f"""
<section class="section" aria-label="Training and evaluation">
<div class="kicker">Model notebook · Through 2025</div>
<h2>How the forecasts were trained</h2>
<div class="tiles">
<div class="tile"><div class="label">Round model</div><div class="value">{report["training"]["rows"]:,}</div>
completed rounds from {report["training"]["fights"]:,} fights</div>
<div class="tile"><div class="label">Fight clock</div><div class="value">{clock["train_rows"]:,}</div>
15-second samples from {clock["train_fights"]:,} fights</div>
<div class="tile"><div class="label">ESPN play-by-play</div><div class="value">{pbp["train_rows"]:,}</div>
event-aware samples from {pbp["train_fights"]:,} fights</div>
</div>
<div class="card"><h2>How well did it work?</h2>
<p>The model picked the winner after round one in <b>{first["accuracy"]:.1%}</b> of {first["n"]} fights
in the 2026 retrospective. The 60-second submission model struggled. Its Brier score was
{pbp["submission60"]["holdout"]["brier"]:.4f} against {pbp["submission60"]["constant_brier"]:.4f}
for a constant forecast. Lower is better.</p>
<p>The market midpoint predicted winners more accurately on the matched sample.
{paper} Minute bars cannot prove fills.
Video has no influence on these forecasts.</p>
<details><summary style="cursor:pointer">Explore {len(folds)} seasons of training</summary>
<p class="note">Each season is scored using only earlier fights. The table shows the earlier winner model
(current-round statistics only) with regularization set to 1. The forecasts above add the pre-fight model,
strike and control shares, trends and a learned scorecard.</p>
<table style="width:100%"><thead><tr><th>Season</th><th>Train rows</th><th>Test rows</th>
<th>Brier</th></tr></thead><tbody>{rows}</tbody></table></details>
</div><p class="note" style="margin-top:16px">Historical estimates from UFCStats and ESPN.
<a href="https://github.com/nojanpourjafar/ufc-analyzer/blob/inplay-round-model/INPLAY.md">Run the local
monitor and review the experiment</a></p></section>"""


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with cli_errors():
        snaps = [snapshot(key) for key in BOUTS]
        data = json.dumps(snaps, separators=(",", ":"), allow_nan=False)
        payload = (
            '<script type="application/json" id="fight-data">' + data.replace("<", "\\u003c") + "</script>"
        )
        html = page(
            "Ringside · UFC fight replay",
            BODY + training_section(),
            "ringside.html",
            description="Replay past UFC rounds and explore how the forecast changes as a fight unfolds.",
            scripts=payload + SCRIPTS,
        )
        with staged_files(Path("docs")) as staging:
            (staging / "ringside.html").write_text(html, encoding="utf-8")
