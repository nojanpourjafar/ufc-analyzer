"""Guard the trained Ringside models, since the video StateModel still returns 50/50."""

import json
import re

import numpy as np
import pytest

from scripts import ufc_ringside
from ufc_analyzer import inplay
from ufc_analyzer import inplay_risk as risk
from ufc_analyzer import inplay_rounds as detail
from ufc_analyzer.features import FEATURES

# The round model stores positional weights. Its six priors are ordered as in inplay_history._walk.
PRIORS = ("elo", "win_rate", "submission_win", "submission_loss", "ko_win", "ko_loss")
ALLOWED = {
    *PRIORS,
    "margin",
    "margin_per_round_left",
    "rounds_remaining",
    "kd",
    "sig_landed",
    "sig_attempted",
    "td_landed",
    "td_attempted",
    "sub_att",
    "ctrl_sec",
    "knockDowns",
    "sigStrikesLanded",
    "sigStrikesAttempted",
    "takedownsLanded",
    "takedownsAttempted",
    "submissions",
    "timeInControl",
    "intercept",
    "seconds_remaining",
    "round_seconds",
    "rounds_completed",
    "absolute_elo_gap",
    "submission_win_sum",
    "submission_loss_sum",
    "ko_win_sum",
    "ko_loss_sum",
    "submission attempt",
    "takedown",
    "takedown attempt",
    "knockdown",
    "reversal",
    "decayed submission attempt",
    "decayed takedown",
    "decayed takedown attempt",
    "decayed knockdown",
    "decayed reversal",
}
# Inputs the combined winner model adds to the shipped ones; the scorecard reads JUDGE per round.
ADDED = {
    "prefight_logit",
    "share_sig",
    "share_head",
    "share_ctrl",
    "share_ground",
    "trend_sig",
    "trend_head",
    "trend_td",
    "trend_ctrl",
    "scorecard_lead",
    "scorecard_win",
}
JUDGE = {"kd", "head_l", "body_l", "leg_l", "ground_l", "td_l", "sub", "rev", "ctrl"}
FORBIDDEN = re.compile(
    r"odds|price|market|kalshi|bid|ask|name|nationality|crowd|commentary|audio", re.IGNORECASE
)


def test_prefight_feature_allow_list():
    allowed = {
        "elo_logit",
        "ufc_fights_diff",
        "win_rate_diff",
        "form_last3_diff",
        "finish_rate_diff",
        "finished_rate_diff",
        "days_since_last_diff",
        "age_diff",
        "height_in_diff",
        "reach_in_diff",
        "sig_landed_pm_diff",
        "sig_absorbed_pm_diff",
        "sig_accuracy_diff",
        "sig_defence_diff",
        "td_per15_diff",
        "td_accuracy_diff",
        "td_defence_diff",
        "sub_att_per15_diff",
        "kd_per15_diff",
        "ctrl_share_diff",
        "debut_diff",  # first UFC fight or not: known before the bout
        # time away and earlier fights against what those opponents usually allowed
        "log_gap_diff",
        "gap_year_diff",
        "gap_two_diff",
        "busy_diff",
        "adj_sig_off_diff",
        "adj_sig_def_diff",
        "adj_td_off_diff",
        "adj_td_def_diff",
        "adj_ctrl_diff",
        # two more ratings from earlier results
        "elo_glicko_fast",
        "elo_method",
    }
    assert not {name for name in FEATURES if FORBIDDEN.search(name)}
    assert set(FEATURES) <= allowed


def test_combined_model_feature_allow_list():
    w = inplay.load_weights()["combined"]
    names = {*w["features"], *w["judge_features"], *detail.STATS}
    assert not {name for name in names if FORBIDDEN.search(name)}
    assert set(w["features"]) - set(inplay.WIN_NAMES) == ADDED
    assert set(w["judge_features"]) == JUDGE
    assert len(w["win"]) == 33 and len(w["judge"]) == 9
    live = {key for keys in ufc_ringside.DETAIL for key in keys}
    assert not {name for name in live if FORBIDDEN.search(name)}


def test_fight_state_feature_allow_list():
    weights = json.loads(inplay.WEIGHTS.read_text())
    # Signed differences use the last round and cumulative stats. Context uses absolute totals.
    signed = (*PRIORS, *inplay.ROUND_FIELDS, *inplay.ROUND_FIELDS, "margin", "margin_per_round_left")
    context = ("intercept", *PRIORS, "rounds_completed", "rounds_remaining", *inplay.ROUND_FIELDS)
    clock = json.loads(risk.WEIGHTS.read_text())["features"]
    events = (*risk.ACTIONS, *("decayed " + action for action in risk.ACTIONS))
    features = {*signed, *context, *ufc_ringside.FIELDS, *risk.CLOCK, *events, *clock}
    assert not {name for name in features | ALLOWED if FORBIDDEN.search(name)}
    assert features <= ALLOWED
    assert len(weights["win"]) == len(signed)
    assert len(weights["sub"]) == len(weights["ko"]) == len(signed) + len(context)
    assert tuple(clock) == risk.CLOCK

    a = [1450, 0.4, 0.25, 0.2, 0.2, 0.1]
    b = [1550, 0.55, 0.3, 0.12, 0.15, 0.19]
    x, c = inplay.features(a, b, [[1, 5, -1, 2, 3, 0, 12], [0, -4, -3, 0, -1, 1, -20]], 5)
    assert x[:6].tolist() == pytest.approx([-100, -0.15, -0.05, 0.08, 0.05, -0.09])
    assert x[6:13].tolist() == [0, -4, -3, 0, -1, 1, -20]
    assert x[13:20].tolist() == [1, 1, -4, 2, 2, 1, -8]
    assert x[20:].tolist() == pytest.approx([0.9175699967442783, 0.3058566655814261])
    assert c.tolist() == pytest.approx([1, 3000, 0.95, 0.55, 0.32, 0.35, 0.29, 2, 3, 1, 1, 4, 2, 2, 1, 8])


@pytest.mark.parametrize(("now", "elo_a"), [(0, 1500), (360, 1550), (720, 1450)])
def test_swapping_fighters_swaps_every_probability_exactly(now, elo_a):
    priors = np.array([[elo_a, 0.4, 0.25, 0.2, 0.2, 0.1], [1550, 0.55, 0.3, 0.12, 0.15, 0.19]])
    if now == 360:
        priors[0] = priors[1]  # Only the round stats distinguish these fighters.
    first = np.array([[1, 26, 44, 2, 4, 0, 42], [0, 21, 45, 0, 1, 0, 30]])
    second = np.array([[0, 16, 36, 1, 1, 1, 25], [0, 20, 39, 1, 2, 0, 45]])

    def probabilities(step):
        fight = ufc_ringside.Fight("test", "2026-01-24", ["A", "B"][::step], 5, priors[::step])
        fight.plays = [
            (1, "round start", 1),
            (301, "round end", 1),
            (360, "round start", 2),
            (660, "round end", 2),
            (720, "round start", 3),
        ]
        fight.rounds = {1: (360, first[::step]), 2: (720, second[::step])}
        return fight.state(now)["p"]

    forward = probabilities(1)
    reverse = probabilities(-1)
    assert forward["a"] != forward["b"]
    suffixes = ("", "_sub", "_ko", "_decision") if now else ("",)
    assert reverse == {
        other + suffix: forward[side + suffix]
        for side, other in (("a", "b"), ("b", "a"))
        for suffix in suffixes
    }


def test_contact_features_are_geometry_and_a_shorts_match_only():
    from ufc_analyzer.vision import contact_features as cf

    allowed = {
        "contact_frac", "both_tracked_frac", "cut_frac", "aspect", "members", "region_speed",
        "region_height_spread", "identity_known_frac", "joint_frac", "tracked_frac", "y_rel",
        "height_rel", "speed",
        "shorts_shown",  # which fighter is visible, by colours learned from the same video
    }  # fmt: skip
    names = {*cf.SHARED, *cf.FIGHTER}
    assert names <= allowed
    assert not {n for n in names if FORBIDDEN.search(n)}
    assert set(cf.GEOMETRY) <= set(cf.SHARED)
    import inspect

    from ufc_analyzer.vision import position_model

    for module in (cf, position_model):
        assert "mobilenet" not in inspect.getsource(module).lower()


def test_no_code_path_loads_imagenet_features():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for path in [*(root / "scripts").glob("*.py"), *(root / "ufc_analyzer").rglob("*.py")]:
        assert "mobilenet" not in path.read_text().lower(), path
