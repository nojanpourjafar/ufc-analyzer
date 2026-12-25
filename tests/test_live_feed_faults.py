"""What the live forecast does and says when the statistics feed misbehaves, on a fake clock."""

import json

import numpy as np
import pytest

from scripts import ufc_ringside as screen
from ufc_analyzer import inplay
from ufc_analyzer import inplay_prefight as prefight
from ufc_analyzer.ringside_fight import Fight

T0 = 1_780_000_000.0
START1, END1, START2, END2, START3 = 0, 300, 360, 660, 720


def play(t, kind, n):
    return {"wallclock": T0 + t, "type": {"text": kind}, "period": {"number": n}}


PLAYS = [
    play(START1, "Round Start", 1),
    play(END1, "Round End", 1),
    play(START2, "Round Start", 2),
    play(END2, "Round End", 2),
    play(START3, "Round Start", 3),
]


def body(athlete, sig):
    values = dict.fromkeys(screen.FIELDS, 0) | {"sigStrikesLanded": sig, "sigStrikesAttempted": 2 * sig}
    stats = [{"name": k, "value": v} for k, v in values.items()]
    return {"$ref": f"/competitors/{athlete}/statistics/0", "splits": {"categories": [{"stats": stats}]}}


def watch(monkeypatch, steps):
    """Run the real poll loop. Each step is (seconds after round 1 began, strikes A, strikes B)."""
    fight = Fight(
        "E/competitions/F",
        "2026-03-07",
        ["Alpha", "Beta"],
        3,
        (np.zeros(6), np.zeros(6)),
    )
    fight.ids = ["1", "2"]
    now, at, seen = [T0], [0], []

    def get(url, timed=False):
        if "/plays" in url:
            found = {"items": [p for p in PLAYS if p["wallclock"] <= now[0]]}
        elif "/markets" in url:
            found = {"markets": []}
        else:
            athlete = "1" if "/competitors/1/" in url else "2"
            found = body(athlete, steps[at[0]][int(athlete)])
        return (found, now[0]) if timed else found

    def sleep(_):
        seen.append(fight.state(now[0]))
        at[0] += 1
        if at[0] == len(steps):
            raise InterruptedError
        now[0] = T0 + steps[at[0]][0]

    now[0] = T0 + steps[0][0]
    monkeypatch.setattr(screen, "get", get)
    monkeypatch.setattr(screen.time, "time", lambda: now[0])
    monkeypatch.setattr(screen.time, "sleep", sleep)
    with pytest.raises(InterruptedError):
        screen.poll(fight)
    return fight, seen


def stored(fight):
    return {n: v[1][:, 1].tolist() for n, v in fight.rounds.items()}


def test_totals_that_stopped_before_the_bell_are_not_a_whole_round(monkeypatch):
    fight, seen = watch(monkeypatch, [(5, 0, 0), (60, 8, 5), (200, 8, 5), (305, 8, 5)])
    assert stored(fight) == {}
    assert "round 1 totals stopped updating before the bell" in seen[-1]["model"]["why"]
    # The feed catches up during the same break: now it is the round.
    fight, _ = watch(monkeypatch, [(5, 0, 0), (60, 8, 5), (305, 8, 5), (320, 30, 20), (340, 31, 20)])
    assert stored(fight) == {1: [31, 20]}


def test_a_fighter_held_down_to_the_bell_does_not_lose_the_round(monkeypatch):
    fight, _ = watch(monkeypatch, [(5, 0, 0), (60, 8, 5), (290, 30, 5), (305, 30, 5)])
    assert stored(fight) == {1: [30, 5]}


def test_a_quiet_finish_to_a_round_is_still_a_round(monkeypatch):
    fight, _ = watch(monkeypatch, [(5, 0, 0), (250, 30, 20), (305, 30, 20)])
    assert stored(fight) == {1: [30, 20]}


def test_a_round_that_was_never_stored_is_named(monkeypatch):
    steps = [(5, 0, 0), (290, 30, 20), (305, 30, 20), (370, 30, 20), (665, 30, 20), (730, 70, 50)]
    fight, seen = watch(monkeypatch, steps)
    assert stored(fight) == {1: [30, 20]}
    last = seen[-1]
    assert last["through"] == 1
    assert "round 2 totals were missed; forecast stops after round 1" in last["model"]["why"]
    assert last["reason"] == "round 2 totals were missed; forecast stops after round 1"


def test_joining_mid_fight_says_the_earlier_rounds_were_missed(monkeypatch):
    _, seen = watch(monkeypatch, [(400, 30, 20), (410, 32, 21)])
    assert seen[-1]["model"] == {
        "winner": "elo",
        "why": "round 1 totals were missed; forecast is pre-fight Elo",
        "history_through": None,
    }


def test_totals_revised_down_after_a_stored_round_are_reported(monkeypatch):
    fight, seen = watch(monkeypatch, [(5, 0, 0), (290, 30, 20), (305, 30, 20), (370, 27, 20), (380, 40, 25)])
    assert stored(fight) == {1: [30, 20]}
    assert "revised down" not in seen[2]["model"]["why"]
    assert "revised down" in seen[-1]["model"]["why"]


@pytest.mark.parametrize(
    "damage",
    [
        lambda w: w.update(win=[[v] for v in w["win"]]),
        lambda w: w["combined"].update(win=[w["combined"]["win"]]),
        lambda w: w["sub"].pop(),
        lambda w: w["ko"].__setitem__(0, float("nan")),
        lambda w: w.update(timing=[]),
        lambda w: w.update(timing=None),
    ],
    ids=["nested-win", "nested-combined", "short-sub", "nan-ko", "empty-timing", "no-timing"],
)
def test_broken_method_and_timing_heads_are_refused(tmp_path, damage):
    w = inplay.load_weights()
    damage(w)
    path = tmp_path / "weights.json"
    path.write_text(json.dumps(w))
    with pytest.raises(ValueError, match="does not match this code"):
        inplay.load_weights(path)


def tables(tmp_path):
    """Three cards, every bout with stats."""
    fights = "date,event,bout,fighter_a,fighter_b,result,method,round,minutes,weight_class\n"
    stats = "event,bout,fighter,kd,sig_landed,sig_attempted,td_landed,td_attempted,sub_att,ctrl_sec\n"
    for i, day in enumerate(["2009-03-01", "2024-09-01", "2025-03-01"]):
        for j, (a, b) in enumerate([("Alpha", "Beta"), ("Gamma", "Delta")]):
            fights += f"{day},Card {i},{a} vs. {b},{a},{b},{(i + j) % 2},Decision,3,15,Open\n"
            for who in (a, b):
                stats += f"Card {i},{a} vs. {b},{who},0,{10 + i + j},30,1,2,0,60\n"
    files = {
        "fights": fights,
        "fight_stats": stats,
        "fighters": "name,height_in,reach_in,stance,dob\nAlpha,70,70,,1990-01-01\nBeta,71,72,,1991-01-01\n",
        "odds": "date,red,blue,red_odds,blue_odds,winner\n",
    }
    for name, text in files.items():
        (tmp_path / f"{name}.csv").write_text(text)
    return files


def matchup(tmp_path):
    return prefight.matchup("2026-03-07", "2026-03-07", "Alpha", "Beta", data_dir=tmp_path)


@pytest.mark.parametrize(
    ("name", "cut", "why"),
    [
        ("fights", lambda t: t.split("\n")[0] + "\n", "fights.csv has no rows"),
        ("fight_stats", lambda t: t.split("\n")[0] + "\n", "fight_stats.csv has no rows"),
        ("fighters", lambda t: t.split("\n")[0] + "\n", "fighters.csv has no rows"),
        ("fight_stats", lambda t: t[:-5], "fight_stats.csv is half-written"),
        ("fighters", lambda t: t[:-5], "fighters.csv is half-written"),
        ("fight_stats", lambda t: "".join(t.splitlines(True)[:-4]), "fight_stats.csv is behind fights.csv"),
        (
            "fight_stats",
            lambda t: "".join(x for x in t.splitlines(True) if not x.startswith("Card 0")),
            "fight_stats.csv is behind fights.csv",
        ),
    ],
)
def test_damaged_prefight_tables_give_a_one_line_reason(tmp_path, name, cut, why):
    files = tables(tmp_path)
    assert matchup(tmp_path)[1] == "2025-03-01"
    (tmp_path / f"{name}.csv").write_text(cut(files[name]))
    with pytest.raises(ValueError, match=why) as error:
        matchup(tmp_path)
    assert "\n" not in str(error.value)
