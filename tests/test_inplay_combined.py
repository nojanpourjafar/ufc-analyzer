"""The combined winner model: one path for training and live, stated fallbacks, strict weights."""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import ufc_ringside as screen
from tests.test_inplay import prefight_tables, raw_cards
from ufc_analyzer import inplay
from ufc_analyzer import inplay_history as history
from ufc_analyzer import inplay_prefight as prefight
from ufc_analyzer import inplay_rounds as detail
from ufc_analyzer import inplay_training as training

SIG, HEAD, TD, CTRL = (detail.STATS.index(k) for k in ("sig_l", "head_l", "td_l", "ctrl"))


def zero_weights(**combined):
    """Weights whose winner is 50/50 except for the named combined inputs."""
    win = [combined.get(name, 0.0) for name in inplay.COMBINED_NAMES]
    risk = [0.0] * 38
    return {
        "win": [0.0] * 22,
        "sub": risk,
        "ko": risk,
        "combined": {"win": win, "judge": [0.0] * len(inplay.JUDGE_NAMES)},
    }


def one_round():
    """Corner A lands 30 significant strikes to 10, everything else level."""
    stats = np.zeros((1, 2, len(detail.STATS)))
    stats[0, :, SIG] = 30, 10
    x, c = inplay.features(np.zeros(6), np.zeros(6), stats[:, 0, :7] - stats[:, 1, :7], 3)
    return x, c, detail.layout(stats)


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def test_winner_reads_the_prefight_logit_and_the_strike_share():
    x, c, r = one_round()
    # share = (30 - 10) / (30 + 10 + 10) = 0.4; with a level scorecard the judge inputs add nothing.
    w = zero_weights(prefight_logit=1.0, share_sig=2.0)
    p, used = detail.winner(w, x, c, r, 3, 0.3)
    assert used == {"winner": "combined", "why": ""}
    assert p["a"] == pytest.approx(sigmoid(0.3 + 2 * 0.4))
    assert p["a"] + p["b"] == pytest.approx(1)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"pre": None}, "no pre-fight forecast"),
        ({"r": None}, "round detail missing"),
        ({"r": "nan"}, "round detail missing"),
    ],
)
def test_missing_input_scores_with_the_shipped_head_and_says_so(change, why):
    x, c, r = one_round()
    w = zero_weights(prefight_logit=1.0)
    w["win"] = [0.0] * 6 + [0.0, 0.1] + [0.0] * 14  # shipped head: the last round's significant strikes
    args = {"r": r, "pre": 0.3} | change
    if isinstance(args["r"], str):
        args["r"] = r.copy()
        args["r"][0, 1, detail.USED[HEAD]] = np.nan
    p, used = detail.winner(w, x, c, args["r"], 3, args["pre"])
    assert used == {"winner": "shipped", "why": why}
    assert p["a"] == pytest.approx(sigmoid(0.1 * 20))


def test_committed_combined_model_mirrors_exactly_when_corners_swap():
    w = inplay.load_weights()
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = rng.random((2, 6))
        stats = rng.integers(0, 60, (2, 2, len(detail.STATS))).astype(float)
        pre = float(rng.normal())
        out = []
        for priors, s, z in (((a, b), stats, pre), ((b, a), stats[:, ::-1], -pre)):
            x, c = inplay.features(*priors, s[:, 0, :7] - s[:, 1, :7], 3)
            p, used = detail.winner(w, x, c, detail.layout(s), 3, z)
            assert used["winner"] == "combined"
            out.append(p)
        forward, reverse = out
        for key, value in forward.items():
            assert reverse[("b" if key[0] == "a" else "a") + key[1:]] == value


@pytest.mark.parametrize(
    "damage",
    [
        lambda w: w.pop("version"),
        lambda w: w.update(version=1),
        lambda w: w.pop("combined"),
        lambda w: w["features"].reverse(),
        lambda w: w["combined"]["features"].reverse(),
        lambda w: w["combined"]["win"].pop(),
        lambda w: w["combined"]["judge_features"].pop(),
    ],
)
def test_mismatched_weight_file_is_refused(tmp_path, damage):
    w = inplay.load_weights()
    damage(w)
    path = tmp_path / "weights.json"
    path.write_text(json.dumps(w))
    with pytest.raises(ValueError, match="does not match this code"):
        inplay.load_weights(path)


def espn_body(athlete, total):
    """A competitor statistics response carrying cumulative totals in the order of detail.STATS."""
    v = dict(zip(detail.STATS, total))
    values = {
        "knockDowns": v["kd"],
        "sigStrikesLanded": v["sig_l"],
        "sigStrikesAttempted": v["sig_a"],
        "takedownsLanded": v["td_l"],
        "takedownsAttempted": v["td_a"],
        "submissions": v["sub"],
        "timeInControl": v["ctrl"],
        "reversals": v["rev"],
    }
    for name in [n for keys in screen.DETAIL[1:4] for n in keys]:
        values[name] = 0
    for part in ("Head", "Body", "Leg"):
        # Ground strikes are part of each target's total, the rest sits at distance.
        ground = v["ground_l"] if part == "Head" else 0
        values[f"sigGround{part}StrikesLanded"] = ground
        values[f"sigDistance{part}StrikesLanded"] = v[part.lower() + "_l"] - ground
    stats = [{"name": k, "value": x} for k, x in values.items()]
    return {
        "$ref": f".../competitors/{athlete}/statistics/0",
        "splits": {"categories": [{"stats": stats}]},
    }


@pytest.fixture
def trained(tmp_path, monkeypatch):
    """A small history with varied round data, trained through the real training command."""
    monkeypatch.chdir(tmp_path)
    data = Path("data")
    data.mkdir()
    for module in (history, training):
        monkeypatch.setattr(module, "ROOT", data)
    monkeypatch.setattr(training, "WEIGHTS", tmp_path / "weights.json")
    monkeypatch.setattr(inplay, "WEIGHTS", tmp_path / "weights.json")
    raw_cards(data)
    path = data / "ufc_fight_stats.csv"
    stats = pd.read_csv(path)
    rng = np.random.default_rng(0)
    for i in stats.index:
        head, body, leg = rng.integers(3, 20, 3)
        sig = head + body + leg
        stats.loc[i, ["SIG.STR.", "TOTAL STR."]] = f"{sig} of {sig + 9}"
        stats.loc[i, ["HEAD", "BODY", "LEG"]] = [f"{n} of {n + 3}" for n in (head, body, leg)]
        ground = rng.integers(0, head + 1)
        stats.loc[i, "GROUND"] = f"{ground} of {ground + 1}"
        stats.loc[i, ["KD", "REV."]] = rng.integers(0, 2, 2)
        stats.loc[i, "CTRL"] = f"{rng.integers(0, 4)}:{rng.integers(10, 59)}"
    stats.to_csv(path, index=False)
    prefight_tables(data)
    with (data / "fighters.csv").open("a") as stream:  # a table with no rows at all is refused
        stream.write("Alpha,70,70,,1990-01-01\n")
    training.experiment()
    return data


def test_live_poll_reproduces_the_training_probability(trained, monkeypatch):
    rows = json.loads((trained / "rounds.json").read_text())
    want = {r["n"]: r for r in rows if r["b"] == "Bravo 0"}
    assert {r["model"] for r in rows} == {"combined"}
    table = detail.round_table(pd.read_csv(trained / "ufc_fight_stats.csv"))
    names = ["Alpha", "Bravo 0"]
    per_round = np.stack(
        [[table["Card 2026", "Bravo 0 vs. Alpha", who, n][detail.USED] for who in names] for n in (1, 2)]
    )
    totals = per_round.cumsum(0)

    fight = screen.new_fight(
        "E/competitions/F", "2026-03-01", names, 3, history.priors("2026-03-01", *names), "2026-03-01"
    )
    fight.ids = ["1", "2"]
    start = time.time() - 1000
    plays = [
        {"wallclock": start + t, "type": {"text": kind}, "period": {"number": n}}
        for t, kind, n in [(0, "Round Start", 1), (300, "Round End", 1), (360, "Round Start", 2)]
    ]
    break_two = {"wallclock": start + 660, "type": {"text": "Round End"}, "period": {"number": 2}}
    feed = {"/plays": {"items": plays[:2]}, "/markets": {"markets": []}}

    def show(i):
        for k, athlete in enumerate(fight.ids):
            feed[f"/{athlete}/statistics"] = espn_body(athlete, totals[i, k])

    def get(url, timed=False):
        body = next(v for k, v in feed.items() if k in url)
        return (body, time.time()) if timed else body

    seen = []

    def sleep(_):
        state = fight.state(time.time())
        seen.append((state["p"], state["model"]))
        if len(seen) == 1:
            feed["/plays"] = {"items": [*plays, break_two]}  # the feed still shows round 1 totals
        elif len(seen) == 2:
            feed["/1/statistics"] = espn_body("1", totals[1, 0])  # only one fighter's totals move
        elif len(seen) == 3:
            show(1)
        else:
            raise InterruptedError

    monkeypatch.setattr(screen, "get", get)
    monkeypatch.setattr(screen.time, "sleep", sleep)
    show(0)
    with pytest.raises(InterruptedError):
        screen.poll(fight)

    for (p, used), n in ((seen[0], 1), (seen[3], 2)):
        assert used["winner"] == "combined", used
        assert p == pytest.approx(want[n]["prob"], abs=1e-12)
    # Totals that have not moved, for one fighter or both, are not taken as a round without a strike.
    assert seen[1][0] == seen[2][0] == seen[0][0]


@pytest.mark.parametrize("fault", ["absent", "inconsistent"])
def test_unusable_strike_detail_is_not_read_as_zeros(fault):
    total = dict.fromkeys(detail.STATS, 0) | {"sig_l": 9, "sig_a": 9, "head_l": 9}
    body = espn_body("1", [total[k] for k in detail.STATS])
    stats = body["splits"]["categories"][0]["stats"]
    if fault == "absent":
        stats[:] = [s for s in stats if s["name"] != "reversals"]
    else:  # head, body and leg no longer add up to the landed total
        next(s for s in stats if s["name"] == "sigDistanceHeadStrikesLanded")["value"] = 4
    assert np.isnan(screen.details(body, screen.stats(body, "1"))).all()


def test_unknown_fighter_falls_back_with_the_reason(trained):
    priors = history.priors("2026-03-01", "Alpha", "Nobody Known")
    fight = screen.new_fight("f", "2026-03-01", ["Alpha", "Nobody Known"], 3, priors, "2026-03-01")
    assert fight.pre is None
    assert fight.pre_why == "no pre-fight forecast: unknown fighter Nobody Known"
    fight.plays = [(1, "round start", 1), (301, "round end", 1)]
    row = np.array([0, 10, 20, 0, 0, 0, 0.0])
    fight.rounds, fight.details = {1: (302, np.stack([row, row]))}, {1: np.zeros((2, 5))}
    used = fight.state(303)["model"]
    assert used["winner"] == "shipped" and used["why"] == fight.pre_why
    # The stats source's own spelling is trusted: an unseen name there is a debutant, as in training.
    assert prefight.matchup("2026-03-01", "2026-03-01", "Alpha", "Nobody Known", exact=True)[0] is not None


def test_live_logit_matches_the_training_logit_for_a_debutant(trained):
    """Zed has a profile and no fight before the bout."""
    fights = pd.read_csv(trained / "fights.csv", parse_dates=["date"])
    debut = fights.iloc[-1:].assign(
        date=pd.Timestamp(2026, 3, 1), event="Debut", bout="Zed vs. Alpha", fighter_a="Alpha", fighter_b="Zed"
    )
    fights = pd.concat([fights[fights.date < "2026"], debut])
    fights.to_csv(trained / "fights.csv", index=False)
    (trained / "fighters.csv").write_text(
        "name,height_in,reach_in,stance,dob\nAlpha,70,70,,1990-01-01\nZed,76,80,,2000-01-01\n"
    )
    tables = prefight.load_tables()
    trained_z = prefight.prefight_logits(tables["fights"], tables["fight_stats"], tables["fighters"])[-1]
    forward, through = prefight.matchup("2026-03-01", "2026-03-01", "Alpha", "Zed", exact=True)
    reverse, _ = prefight.matchup("2026-03-01", "2026-03-01", "Zed", "Alpha", exact=True)
    assert forward == pytest.approx(trained_z, abs=1e-12)
    assert reverse == -forward
    assert through == "2025-03-01"
    # From another feed, a profile without fights may belong to a veteran filed under another spelling.
    with pytest.raises(ValueError, match="unknown fighter Zed"):
        prefight.matchup("2026-03-01", "2026-03-01", "Alpha", "Zed")


def test_prices_odds_and_the_result_do_not_move_the_combined_inputs(trained):
    def inputs():
        d = training.with_combined(history.dataset())
        d = d[d.date.str.startswith("2026")]
        judge = inplay.load_weights()["combined"]["judge"]
        return np.stack([detail.combined_x(v.x, v.r, v.total, v.pre, judge) for v in d.itertuples()])

    before = inputs()
    path = trained / "ufc_fight_results.csv"
    raw = pd.read_csv(path)
    raw.loc[raw.EVENT == "Card 2026", ["OUTCOME", "METHOD"]] = ["W/L", "Submission"]
    raw.to_csv(path, index=False)
    fights = pd.read_csv(trained / "fights.csv")
    fights.loc[fights.event == "Card 2026", "result"] = 1 - fights.result
    fights.to_csv(trained / "fights.csv", index=False)
    (trained / "odds.csv").write_text(
        "date,red,blue,red_odds,blue_odds,winner\n2026-03-01,Alpha,Bravo,-900,600,Red\n"
    )
    assert len(before) == 6
    np.testing.assert_array_equal(inputs(), before)
