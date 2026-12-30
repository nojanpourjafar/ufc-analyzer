"""Boundary and leakage checks for the gate arithmetic: each test fails if one comparison, split or guard is bent."""

import numpy as np
import pytest

from ufc_analyzer.vision import gates
from ufc_analyzer.vision.contact_features import FIGHTER, SHARED
from ufc_analyzer.vision.position_model import Matrix

NS, NF = len(SHARED), len(FIGHTER)


def rows(spec):
    return [{"fight": f, "origin": o, "position": p, "control": c} for f, o, p, c in spec]


def feats(n, seed=0, has=None):
    rng = np.random.default_rng(seed)
    has = np.ones(n, bool) if has is None else np.array(has, bool)
    return Matrix(rng.normal(size=(n, NS)), rng.normal(size=(n, NF)), rng.normal(size=(n, NF)), has)


def geometry(*cells):
    """Matrix of (has_data, contact_frac, aspect) windows with every other feature zero."""
    shared = np.zeros((len(cells), NS))
    for i, (_, contact, aspect) in enumerate(cells):
        shared[i, SHARED.index("contact_frac")], shared[i, SHARED.index("aspect")] = contact, aspect
    zero = np.zeros((len(cells), NF))
    return Matrix(shared, zero, zero, np.array([c[0] for c in cells]))


# ---------- pilot minimums sit exactly on the line ----------


def test_pilot_minimums_are_met_exactly_at_the_limits():
    # 200 audit contacts over 5 fights, of which exactly 100 are clear over exactly 4 fights
    spec = [(f"f{i % 4}", "audit", "clinch", "A") for i in range(100)]
    spec += [("f4", "audit", "clinch", "unclear")] * 100
    short, _ = gates.pilot_minimums(rows(spec))
    assert short == []
    short, _ = gates.pilot_minimums(rows(spec[1:]))  # 199 contacts, 99 clear
    assert len(short) == 2
    three_fights = [(f"f{i % 3}", "audit", "clinch", "A") for i in range(100)] + spec[100:]
    short, _ = gates.pilot_minimums(rows(three_fights))
    assert any(s.startswith("clear control labels: 100 over 3 fights") for s in short)


def test_class_is_supported_at_exactly_thirty_windows_over_three_fights():
    spec = [(f"f{i % 3}", "audit", "back", "A") for i in range(30)]
    assert gates.pilot_minimums(rows(spec))[1] == ["back"]
    assert gates.pilot_minimums(rows(spec[:29]))[1] == []
    two = [(f"f{i % 2}", "audit", "back", "A") for i in range(40)]
    assert gates.pilot_minimums(rows(two))[1] == []


# ---------- threshold tuning and the a-priori rule ----------


def test_threshold_picks_the_lowest_cutoff_among_equally_accurate_ones():
    # cut-offs .6 and .7 both keep >= .6 coverage and are 100% right; the lowest one wins
    assert gates.tune_threshold([0.9, 0.8, 0.7, 0.6], [1, 1, 1, 1]) == pytest.approx(0.6)


def test_geometry_rule_edges():
    m = geometry(
        (True, 0.5, 0.0), (True, 0.49, 0.0), (True, 0.9, np.log(1.2)), (True, 0.9, np.log(1.2) + 1e-6),
        (False, 0.9, 0.0),
    )  # fmt: skip
    assert gates.geometry_rule(m) == ["clinch", "apart", "clinch", "ground", None]


# ---------- audit windows never train, folds skip instead of passing ----------


def labelled(n_fights, per=6, origin_of=lambda k: "audit" if k % 2 else "proposal", control_of=lambda k: "A"):
    spec = [
        (f"f{f}", origin_of(k), ("clinch", "ground", "back")[k % 3], control_of(k))
        for f in range(n_fights)
        for k in range(per)
    ]
    return rows(spec), {f"f{f}": [f"a{f}", f"b{f}"] for f in range(n_fights)}


def test_audit_labels_alone_cannot_train_a_fold():
    r, athletes = labelled(4, origin_of=lambda k: "audit")
    pred = gates.cross_predict(r, feats(len(r)), athletes, "fight")
    assert pred["index"] == []


def test_fold_without_a_control_model_is_skipped_not_scored():
    # proposals are all 'unclear', so no control model can be fitted; the audit windows stay unscored
    r, athletes = labelled(4, control_of=lambda k: "unclear")
    for x in r:
        if x["origin"] == "audit":
            x["control"] = "A"
    pred = gates.cross_predict(r, feats(len(r)), athletes, "fight")
    assert pred["index"] == []
    score = gates.score_protocol(r, pred, [], draws=5)
    assert any("incomplete audit predictions" in s for s in score["missing"])
    assert set(gates.g1_contact(score).values()) == {None}


def test_inner_threshold_search_needs_three_training_fights(monkeypatch):
    calls = []
    real = gates._inner_threshold
    monkeypatch.setattr(gates, "_inner_threshold", lambda *a: calls.append(1) or real(*a))
    for n_fights, expected in ((3, 0), (4, 4)):
        calls.clear()
        r, athletes = labelled(n_fights, per=12, control_of=lambda k: "AB"[k % 2])
        gates.cross_predict(r, feats(len(r)), athletes, "fight")
        assert len(calls) == expected


def test_majority_baseline_comes_from_training_labels_only():
    spec = [("f0", "audit", "ground", "A")] * 20
    spec += [("f1", "proposal", "clinch", "A")] * 3 + [("f1", "proposal", "ground", "A")] * 2
    spec += [("f2", "proposal", "clinch", "A")] * 3 + [("f2", "proposal", "ground", "A")] * 2
    r = rows(spec)
    pred = gates.cross_predict(
        r, feats(len(r)), {"f0": ["a", "b"], "f1": ["c", "d"], "f2": ["e", "f"]}, "fight"
    )
    assert pred["index"] == list(range(20)) and set(pred["majority"]) == {"clinch"}


def test_window_without_data_gets_no_baseline_answer():
    r, athletes = labelled(3, per=12, control_of=lambda k: "AB"[k % 2])
    m = feats(len(r))
    gone = next(i for i, x in enumerate(r) if x["fight"] == "f0" and x["origin"] == "audit")
    has = m.has_data.copy()
    has[gone] = False
    pred = gates.cross_predict(r, Matrix(m.shared, m.a, m.b, has), athletes, "fight")
    k = pred["index"].index(gone)
    assert pred["model"][k] is None and pred["majority"][k] is None


def test_threshold_is_tuned_on_contact_windows_that_carry_a_control_label(monkeypatch):
    seen = []
    real = gates.tune_threshold
    monkeypatch.setattr(gates, "tune_threshold", lambda conf, ok: seen.append(len(conf)) or real(conf, ok))
    train = [("f0", "proposal", ("clinch", "ground")[k % 2], "AB"[k % 2]) for k in range(12)]
    held = [("f1", "proposal", "apart", "none")] * 3 + [("f1", "proposal", "clinch", "A")] * 2
    held += [("f1", "proposal", "ground", None)] * 2
    r = rows(train + held)
    position, control = [x["position"] for x in r], [x["control"] for x in r]
    gates._inner_threshold(feats(len(r)), position, control, [(list(range(12)), list(range(12, 19)))], 1.0, 0)
    assert seen == [2]  # the apart windows and the unlabeled ones are left out


def test_bootstrap_reports_a_95_percent_interval(monkeypatch):
    asked = []
    real = np.percentile
    monkeypatch.setattr(gates.np, "percentile", lambda v, q: asked.append(list(q)) or real(v, q))
    gates.bootstrap(lambda s: 0.0, ["a", "b"], draws=5)
    assert asked == [[2.5, 97.5]]


# ---------- a supported class must be backed by scored windows ----------


def test_supported_class_without_scored_windows_withholds_everything():
    audit = rows([(f"f{i % 5}", "audit", "clinch", "A") for i in range(250)])
    pred = {name: ["clinch"] * 250 for name in gates.BASELINES}
    pred.update(index=list(range(250)), model=["clinch"] * 250, control=["A"] * 250)
    score = gates.score_protocol(audit, pred, ["ground"], draws=5)
    assert "insufficient scored windows for supported classes" in score["missing"]
    assert set(gates.g1_contact(score).values()) == {None}
    assert score["g2"]["ground"]["verdict"] == "inconclusive"


def test_window_the_model_cannot_read_counts_as_unscored_and_withholds_the_verdict():
    audit = rows([(f"f{i % 5}", "audit", "clinch", "A") for i in range(250)])
    pred = {name: ["clinch"] * 250 for name in gates.BASELINES}
    pred.update(index=list(range(250)), model=[None] + ["clinch"] * 249, control=["A"] * 250)
    score = gates.score_protocol(audit, pred, [], draws=5)
    assert "incomplete audit predictions: 249 of 250" in score["missing"]
    assert set(gates.g1_contact(score).values()) == {None}


def test_joint_score_counts_only_windows_the_founder_gave_to_a_fighter():
    spec = [("f0", "audit", "clinch", "A")] * 2 + [("f1", "audit", "clinch", "none")] * 2
    r = rows(spec)
    pred = {name: ["clinch"] * 4 for name in gates.BASELINES}
    pred.update(index=list(range(4)), model=["clinch"] * 4, control=["A", "A", "A", "A"])
    score = gates.score_protocol(r, pred, [], draws=5)
    assert score["control"]["joint"] == 1.0  # 2 of the 2 A/B windows; the two 'none' windows are not in it
    assert score["control"]["accuracy"] == 0.5  # accuracy does include 'none': 2 of 4


# ---------- label log and repeat agreement ----------


def _repeat(w, pos, ctl, blind, source="person"):
    return {
        "window": w,
        "key": ("r:" if blind else "") + w,
        "blind": blind,
        "position": pos,
        "control": ctl,
        "source": source,
    }


def test_exactly_ten_repeats_are_enough_to_report_agreement():
    from ufc_analyzer.vision import agreement

    rs = []
    for i in range(10):
        rs += [_repeat(f"w{i}", "clinch", "A", False), _repeat(f"w{i}", "clinch", "A", True)]
    assert agreement.consistency(rs, draws=20)["position"]["agreement"] == 1.0


def test_control_agreement_leaves_out_a_pair_where_either_label_is_apart():
    from ufc_analyzer.vision import agreement

    rs = [_repeat("w0", "clinch", "A", False), _repeat("w0", "apart", "A", True)]
    rs += [_repeat("w1", "apart", "none", False), _repeat("w1", "clinch", "none", True)]
    assert agreement.consistency(rs, draws=5)["control"]["labels"] == 0


def test_only_the_founders_labels_are_paired():
    from ufc_analyzer.vision import agreement

    rs = [_repeat("w0", "clinch", "A", False), _repeat("w0", "clinch", "A", True, source="model")]
    assert agreement.pairs(rs) == []


def test_label_log_rejects_unknown_positions_and_recognises_blind_repeats():
    from ufc_analyzer.vision import labels

    bad = '{"id": "x", "key": "k", "position": "mount", "source": "person"}'
    good = '{"id": "y", "key": "k", "position": "ground", "source": "person"}'
    assert [r["id"] for r in labels.parse([bad, good])] == ["y"]
    assert labels.is_blind({"key": "r:abc"}) and labels.is_blind({"key": "abc", "blind": True})
    assert not labels.is_blind({"key": "abc"})


def test_danger_head_needs_five_positives_and_five_negatives():
    from ufc_analyzer.vision import danger

    x = np.arange(20, dtype=float).reshape(-1, 1)
    assert danger.fit_head(x, [1] * 5 + [0] * 15) is not None
    assert danger.fit_head(x, [1] * 4 + [0] * 16) is None
    assert danger.fit_head(x, [1] * 15 + [0] * 5) is not None
    assert danger.fit_head(x, [1] * 16 + [0] * 4) is None


# ---------- G2: the verdict reads the fight-level interval, not the point estimate ----------


def g2_ground(misses, ground=25):
    """A perfect model against baselines that call `misses[f]` of fight f's ground windows clinch."""
    spec = [
        (f"f{f}", "audit", "ground" if k < ground else "clinch", "A") for f in range(5) for k in range(50)
    ]
    r = rows(spec)
    truth = [x["position"] for x in r]
    base = [
        "clinch" if x["position"] == "ground" and (i % 50) < misses[i // 50] else x["position"]
        for i, x in enumerate(r)
    ]
    pred = {name: base for name in gates.BASELINES}
    pred.update(index=list(range(250)), model=truth, control=["A"] * 250)
    score = gates.score_protocol(r, pred, ["ground"], draws=200)
    assert score["missing"] == []
    return score["g2"]["ground"]


def test_g2_passes_only_when_the_interval_clears_zero_and_the_gain_clears_the_margin():
    assert g2_ground([5] * 5)["verdict"] == "pass"  # gain .11 in every fight
    assert g2_ground([1] * 5)["verdict"] == "below margin"  # gain .02 in every fight, interval above 0


def test_g2_gain_from_one_fight_alone_is_inconclusive():
    g = g2_ground([25, 0, 0, 0, 0])  # pooled gain .11, but a resample without that fight gains exactly 0
    assert g["delta_f1"] > gates.THRESHOLDS["margin"] and g["ci"][0] == 0.0
    assert g["verdict"] == "inconclusive"


def test_g2_gain_exactly_at_the_margin_passes(monkeypatch):
    monkeypatch.setitem(gates.THRESHOLDS, "margin", 0.125)  # a binary fraction, so the tie is exact
    g = g2_ground([2] * 5, ground=9)  # baseline F1 14/16 in every fight, model 1.0
    assert g["delta_f1"] == 0.125 and g["verdict"] == "pass"


def test_g2_compares_against_the_strongest_baseline():
    spec = [(f"f{f}", "audit", "ground" if k < 25 else "clinch", "A") for f in range(5) for k in range(50)]
    r = rows(spec)
    truth = [x["position"] for x in r]
    weak = ["clinch"] * 250
    strong = [
        "clinch" if x["position"] == "ground" and i % 50 < 5 else x["position"] for i, x in enumerate(r)
    ]
    pred = {"majority": weak, "geometry": strong, "lr_geometry": weak}
    pred.update(index=list(range(250)), model=truth, control=["A"] * 250)
    g = gates.score_protocol(r, pred, ["ground"], draws=20)["g2"]["ground"]
    assert g["best_baseline"] == "geometry"


def test_danger_gate_does_not_pass_when_the_fight_interval_only_touches_zero(monkeypatch):
    from tests.test_danger import g3_sample
    from ufc_analyzer.vision import danger

    rows, events, athletes = g3_sample()
    monkeypatch.setattr(danger.gates, "bootstrap", lambda stat, fights, draws=1000, seed=0: (0.0, 1.0))
    out = danger.g3(rows, events, athletes, "fight", draws=5)
    assert all(v["delta_f1"] > 0 for v in out["vs"].values())  # the point estimate alone would pass
    assert {v["verdict"] for v in out["vs"].values()} == {"inconclusive"} and out["verdict"] == "not shown"


def test_contact_verdicts_pass_exactly_at_each_threshold_and_fail_just_below():
    def verdicts(f1, accuracy, coverage, joint):
        score = {
            "position_macro_f1": f1,
            "control": {"accuracy": accuracy, "coverage": coverage, "joint": joint},
        }
        return gates.g1_contact(score)

    t = gates.THRESHOLDS
    assert verdicts(t["f1"], t["control_accuracy"], t["coverage"], t["joint"]) == dict.fromkeys(
        ("position_macro_f1", "control_accuracy", "joint"), True
    )
    below = verdicts(t["f1"] - 1e-9, t["control_accuracy"] - 1e-9, t["coverage"], t["joint"] - 1e-9)
    assert below == dict.fromkeys(("position_macro_f1", "control_accuracy", "joint"), False)
    assert (
        verdicts(1, 1, t["coverage"] - 1e-9, 1)["control_accuracy"] is False
    )  # accuracy alone is not enough
    assert verdicts(1, t["control_accuracy"] - 1e-9, 1, 1)["control_accuracy"] is False  # nor coverage alone


# ---------- the danger stage's stacked position model is refit outside each fight and its fighters ----------


def stack_rows(origin="proposal", fights=("a", "b", "c"), per=12):
    rng = np.random.default_rng(3)
    return [
        {
            "fight": f,
            "origin": origin,
            "has_data": True,
            "round": 1,
            "active": 3.0 * k,
            "position": ("clinch", "ground", "back")[k % 3],
            "control": "AB"[k % 2],
            "shared": rng.normal(size=2).tolist(),
            "a": rng.normal(size=1).tolist(),
            "b": rng.normal(size=1).tolist(),
        }
        for f in fights
        for k in range(per)
    ]


def test_stacked_position_model_never_trains_on_a_fight_sharing_a_fighter():
    from ufc_analyzer.vision import danger

    r = stack_rows()
    everyone = {"a": {"a", "b", "c"}, "b": {"a", "b", "c"}, "c": {"a", "b", "c"}}
    assert danger.position_rows(r, everyone, set()) is None  # nothing is left to train on
    alone = {f: {f} for f in "abc"}
    assert danger.position_rows(r, alone, set()) is not None  # the same rows do train when nobody is shared


def test_stacked_position_model_never_trains_on_audit_windows():
    from ufc_analyzer.vision import danger

    alone = {f: {f} for f in "abc"}
    assert danger.position_rows(stack_rows(origin="audit"), alone, set()) is None


def test_danger_head_never_trains_on_windows_of_the_audit_set(monkeypatch):
    from tests.test_danger import synthetic
    from ufc_analyzer.vision import danger

    rows, events, athletes = synthetic()
    for r in rows:
        if r["fight"] == "1":
            r["origin"] = "audit"
    sizes = []

    class Stop(Exception):
        pass

    def spy(x, y, c=1.0):
        sizes.append(len(x))
        raise Stop("training inputs captured")

    monkeypatch.setattr(danger, "fit_head", spy)
    with pytest.raises(Stop, match="^training inputs captured$"):
        danger.g3(rows, events, athletes, "fight", draws=5)
    assert sizes == [14 * 200]  # fight 0 held out, fight 1 is audit: 14 of 16 fights train


def test_danger_head_fighter_holdout_drops_every_fight_sharing_a_fighter(monkeypatch):
    from tests.test_danger import synthetic
    from ufc_analyzer.vision import danger

    rows, events, athletes = synthetic()
    athletes["1"][0] = athletes["0"][0]  # fights 0 and 1 share a fighter
    sizes = []

    class Stop(Exception):
        pass

    def spy(x, y, c=1.0):
        sizes.append(len(x))
        raise Stop("training inputs captured")

    monkeypatch.setattr(danger, "fit_head", spy)
    with pytest.raises(Stop, match="^training inputs captured$"):
        danger.g3(rows, events, athletes, "fighter", draws=5)
    assert sizes == [14 * 200]


# ---------- the proof page never turns a missing or unresolved check into a pass ----------


def _g1_status(tmp_path, identity, contact=True, protocols=("fight", "fighter")):
    from scripts import ufc_proof as proof
    from tests.test_proof import SCORE

    score = SCORE | {"g1_contact": dict.fromkeys(SCORE["g1_contact"], contact)}
    report = {"usable": 210, "protocols": dict.fromkeys(protocols, score), "g1_identity": identity}
    return proof.g1(report, tmp_path)["status"]


def test_g1_passes_only_with_every_check_passed_and_identity_resolved(tmp_path):
    ok = {"verdict": "pass", "exits": 100, "swaps": 0, "lost": 0}
    assert _g1_status(tmp_path, ok) == "passed"
    assert _g1_status(tmp_path, ok | {"verdict": "fail"}) == "failed"
    assert _g1_status(tmp_path, ok | {"verdict": "unresolved"}) == "inconclusive"
    assert _g1_status(tmp_path, "unresolved: no exit checks") == "inconclusive"
    assert _g1_status(tmp_path, ok, contact=None) == "inconclusive"  # a withheld contact verdict
    assert _g1_status(tmp_path, ok, protocols=("fight",)) == "inconclusive"  # one holdout never run
    assert _g1_status(tmp_path, ok, contact=False) == "failed"


def test_control_answers_at_exactly_the_threshold_and_abstains_above_it():
    from tests.test_edge_trained import matrix
    from ufc_analyzer.vision.position_model import PositionModel

    m, pos, ctrl, _ = matrix()
    model = PositionModel().fit(m, pos, ctrl)
    _, _, conf = model.predict(m)
    i = int(np.argmax(conf < conf.max()))  # any window; its own confidence becomes the cut-off
    model.threshold = float(conf[i])
    assert model.predict(m)[1][i] is not None
    model.threshold = float(np.nextafter(conf[i], 1.0))
    assert model.predict(m)[1][i] is None


def test_g2_status_follows_the_worst_class_verdict(tmp_path):
    from scripts import ufc_proof as proof
    from tests.test_proof import SCORE

    def status(*verdicts):
        g2 = {f"c{i}": SCORE["g2"]["ground"] | {"verdict": v} for i, v in enumerate(verdicts)}
        report = {"protocols": dict.fromkeys(("fight", "fighter"), SCORE | {"g2": g2})}
        return proof.g2(report)["status"]

    assert status("pass", "pass") == "passed"
    assert status("pass", "below margin") == "failed"
    assert status("below margin", "inconclusive") == "failed"
    assert status("pass", "inconclusive") == "inconclusive"


def test_g4_passes_only_with_the_whole_interval_below_zero(tmp_path):
    from scripts import ufc_proof as proof

    side = {"n": 40, "brier": 0.2, "accuracy": 0.6, "reliability": []}

    def status(interval):
        report = {
            "state": side,
            "round_model": side,
            "elo_only": side,
            "split": {"test_fights": 9},
            "ablation": {"with_video": {"paired_brier": -0.01, "paired_brier_ci": interval}},
        }
        return proof.g4(report)["status"]

    assert status([-0.2, -0.001]) == "passed"
    assert status([-0.2, 0.0]) == "inconclusive"  # touching zero is not a gain
    assert status([-0.3, 0.1]) == "inconclusive"  # a negative midpoint is not enough
    assert status([0.0, 0.2]) == "inconclusive"
    assert status([0.001, 0.2]) == "failed"


def test_g3_status_separates_lost_from_inconclusive_and_withholds_when_nothing_ran():
    from scripts import ufc_proof as proof

    side = {
        "f1": 0.5,
        "precision": 0.5,
        "recall": 0.5,
        "false_alarms_per_round": 1.0,
        "median_warning_s": 4.0,
    }

    def run(delta, lo, hi):
        vs = {
            b: {"delta_f1": delta, "ci": [lo, hi], "verdict": "inconclusive"}
            for b in ("constant", "position")
        }
        one = {"verdict": "not shown", "fights": 9, "horizon": 30.0, "vs": vs} | dict.fromkeys(
            ("model", "constant", "position"), side
        )
        return proof.g3({"horizon": 30.0, "g3": {"fight": one, "fighter": one}})["status"]

    assert run(-0.1, -0.3, 0.1) == "failed"
    assert run(0.0, -0.3, 0.1) == "failed"
    assert run(0.1, -0.1, 0.3) == "inconclusive"
    short = {"verdict": "insufficient", "missing": ["attempts: 3 over 1 fights"]}
    assert proof.g3({"g3": {"fight": short, "fighter": short}})["status"] == "not yet"


def test_subgroup_scores_are_hidden_below_thirty_windows_over_three_fights():
    from scripts import ufc_proof as proof

    def shown(n, fights):
        group = {"orthodox": {"n": n, "fights": fights, "position_macro_f1": 0.8}}
        rows = proof.subgroup_block({"subgroups": {"stance": group}})["rows"]
        return rows[0][3]

    assert shown(30, 3) == 0.8
    assert shown(29, 3) == shown(30, 2) == "too few samples"


# ---------- the identity gate counts each exit once and reports only validated exits ----------


def _exits(n, outcome="ok"):
    return [{"fight": f"f{i // 10}", "exit_id": i % 10, "outcome": outcome} for i in range(n)]


def test_identity_gate_allows_exactly_thirty_lost_and_two_swaps():
    ok = _exits(100)
    lost30 = [x | {"outcome": "lost"} for x in ok[:30]] + ok[30:]
    assert gates.g1_identity(lost30)["verdict"] == "pass"
    assert gates.g1_identity([x | {"outcome": "lost"} for x in ok[:31]] + ok[31:])["verdict"] == "fail"
    assert gates.g1_identity([x | {"outcome": "swap"} for x in ok[:2]] + ok[2:])["verdict"] == "pass"


def test_identity_gate_is_unresolved_when_any_row_is_not_a_validated_unique_exit():
    ok = _exits(100)
    assert gates.g1_identity(ok)["verdict"] == "pass"
    assert (
        gates.g1_identity([*ok, {"fight": "f0", "exit_id": 99, "outcome": "bogus"}])["verdict"]
        == "unresolved"
    )
    again = ok[0] | {"outcome": "swap"}  # the same exit a second time, with a different outcome
    out = gates.g1_identity([*ok, again])
    assert out["verdict"] == "unresolved" and out["exits"] == 100 and out["swaps"] == 0
    spaced = {"fight": " f0", "exit_id": "0 ", "outcome": "ok"}  # exit f0/0 again, padded with spaces
    assert gates.g1_identity([*ok, spaced])["verdict"] == "unresolved"


# ---------- control abstains rather than guess ----------


def test_identity_known_at_exactly_half_still_answers_and_no_contact_needs_no_identity():
    from tests.test_edge_trained import CONTACT, IDENT, matrix
    from ufc_analyzer.vision.position_model import SHOWN, Matrix, PositionModel

    m, pos, ctrl, _ = matrix()
    m.a[:, SHOWN] = m.b[:, SHOWN] = 0  # no shorts seen: continuity alone decides
    model = PositionModel().fit(m, pos, ctrl)

    def answered(identity, contact):
        shared = m.shared.copy()
        shared[:, IDENT], shared[:, CONTACT] = identity, contact
        got_pos, got, _ = model.predict(Matrix(shared, m.a, m.b, m.has_data))
        answers = [c is not None for p, c in zip(got_pos, got) if p != "apart"]
        assert answers
        return answers

    assert all(answered(0.5, 1.0))
    assert not any(answered(0.49, 1.0))
    assert all(answered(0.0, 0.0))  # nobody in contact, so there is nothing to confuse


def test_control_model_needs_three_labeled_contact_windows_and_ignores_apart_ones():
    from tests.test_edge_trained import matrix
    from ufc_analyzer.vision.position_model import PositionModel

    m, pos, ctrl, _ = matrix(30)
    for labeled, expected in ((2, False), (3, True)):
        control = ctrl[:labeled] + [None] * (len(ctrl) - labeled)
        assert (PositionModel().fit(m, pos, control).control is not None) is expected
    apart = ["apart"] * 28 + ["clinch", "ground"]  # 28 'none' labels on apart windows are not contact labels
    control = ["none"] * 28 + ["A", "B"]
    assert PositionModel().fit(m, apart, control).control is None


def test_data_hash_changes_with_any_label():
    from tests.test_edge_trained import matrix
    from ufc_analyzer.vision.position_model import data_hash

    m, *_ = matrix(4)
    base = [{"key": f"k{i}", "origin": "proposal", "position": "clinch", "control": "A"} for i in range(4)]
    digest = data_hash(m, base)
    for field, value in (("origin", "audit"), ("position", "ground"), ("control", "B"), ("key", "z")):
        assert data_hash(m, [base[0] | {field: value}, *base[1:]]) != digest


# ---------- the danger feed never carries audit labels or in-sample model outputs ----------


def _windows_setup(tmp_path, monkeypatch, with_fold):
    import json

    from scripts import ufc_windows as w
    from tests.test_edge_trained import matrix
    from ufc_analyzer.vision.position_model import PositionModel
    from ufc_analyzer.vision.types import Body, ContactRegion, Tracks

    (tmp_path / "v.mp4").write_bytes(b"v")
    (tmp_path / "m.onnx").write_bytes(b"m")
    item = {
        "path": "v.mp4",
        "fight_id": "f",
        "date": "2025-01-01",
        "athlete_ids": ["a", "b"],
        "source": "t",
        "license": "t",
        "start_offset": 0,
        "live": [[10, 40]],
        "boxes": [[0, 0, 1, 1]] * 2,
    }
    (tmp_path / "index.json").write_text(json.dumps([item]))
    region = ContactRegion((0, 0, 100, 50), 10.0, 2, None)
    lost = (Body("lost", None, None, 0.0),) * 2
    tracks = [Tracks(11.0 + 0.5 * i, lost, False, region) for i in range(60)]
    monkeypatch.setattr(w, "load_tracks", lambda item, pose=None: tracks)
    base = {"fight": "f", "source": "person", "position": "clinch", "control": "A"}
    labels = [
        base | {"id": "1", "key": "f:10", "t0": 10.0, "t1": 13.0, "origin": "audit"},
        base | {"id": "2", "key": "f:13", "t0": 13.0, "t1": 16.0, "origin": "proposal"},
    ]
    (tmp_path / "contact.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labels))
    if with_fold:
        m, pos, ctrl, _ = matrix()
        PositionModel().fit(m, pos, ctrl).save(tmp_path / "model" / "folds" / "f", {}, "h")
    argv = ["--index", str(tmp_path / "index.json"), "--labels", str(tmp_path / "contact.jsonl")]
    argv += [
        "--pose",
        str(tmp_path / "m.onnx"),
        "--out",
        str(tmp_path / "out"),
        "--model",
        str(tmp_path / "model"),
    ]
    return w, argv


def _feed(tmp_path):
    import json

    lines = (tmp_path / "out" / "danger" / "windows.jsonl").read_text().splitlines()
    return {r["t0"]: r for r in map(json.loads, lines)}


def test_danger_feed_drops_audit_labels_and_keeps_out_of_fold_probabilities(tmp_path, monkeypatch):
    w, argv = _windows_setup(tmp_path, monkeypatch, with_fold=True)
    assert w.main(argv) == 0
    feed = _feed(tmp_path)
    assert "position" not in feed[10.0] and "control" not in feed[10.0] and feed[10.0]["origin"] == "audit"
    assert feed[13.0]["position"] == "clinch"
    assert "position_probs" in feed[10.0]


def test_fight_without_an_out_of_fold_model_exports_raw_features_only(tmp_path, monkeypatch, capsys):
    w, argv = _windows_setup(tmp_path, monkeypatch, with_fold=False)
    assert w.main(argv) == 0
    assert "no out-of-fold model for f" in capsys.readouterr().out
    feed = _feed(tmp_path)
    assert set(feed) == set(range(10, 40, 3))
    assert all("position_probs" not in r for r in feed.values())


def test_label_status_reports_no_hours_left_only_when_both_minimums_are_reached(tmp_path, monkeypatch):
    from scripts import ufc_label_status as ls
    from tests.test_label_status import build

    monkeypatch.setattr(ls, "MIN_SAVES", 1)
    labeled = [("a", 1, "clinch", "B", 8), ("a", 2, "ground", "A", 16), ("b", 0, "apart", "none", 24)]
    path, audit = build(tmp_path, [("a", 0, "apart", "none", 0), *labeled])  # the first row is undone
    for contacts, clear, done in ((2, 2, True), (2, 3, False), (3, 2, False)):
        monkeypatch.setitem(ls.gates.MINIMUMS, "audit_contacts", contacts)
        monkeypatch.setitem(ls.gates.MINIMUMS, "clear_control", clear)
        hours = ls.status(path, audit)["hours_left"]
        assert (hours == 0.0) is done and (done or hours > 0)


# ---------- the training script keeps audit, shared-fighter and unresolved cases out of every verdict ----------


def _train(monkeypatch, tmp_path, athletes, drop_tracks=()):
    from tests.test_position_model import fixture, run

    labels, tracks = fixture(fights=6, per_fight=150)
    tracks = {f: (None if f in drop_tracks else t) for f, t in tracks.items()}
    code = run(monkeypatch, tmp_path, labels, tracks, athletes)
    return code, labels, tracks


def test_fold_models_exclude_fights_sharing_a_fighter_and_identity_stays_unresolved_without_exit_checks(
    monkeypatch, tmp_path
):
    import json

    from tests.test_position_model import matrix
    from ufc_analyzer.vision.position_model import PositionModel

    athletes = {
        "f0": ["a", "b"],
        "f1": ["a", "c"],
        "f2": ["d", "e"],
        "f3": ["f", "g"],
        "f4": ["h", "i"],
        "f5": ["j", "k"],
    }
    code, labels, tracks = _train(monkeypatch, tmp_path, athletes)
    assert code == 0
    (folder,) = (tmp_path / "out").glob("lr-*")
    kept = [r for r in labels if r["origin"] == "proposal" and r["fight"] not in ("f0", "f1")]
    fold = PositionModel.load(folder / "folds" / "f0")  # f0 shares fighter 'a' with f1
    assert np.allclose(fold.px_mean[: len(SHARED)], matrix(kept, tracks).shared.mean(0))
    report = json.loads((folder / "report.json").read_text())
    assert report["g1_identity"] == "unresolved: no exit checks"


def test_script_withholds_everything_when_a_holdout_cannot_score_every_audit_window(monkeypatch, tmp_path):
    import json

    athletes = {
        f"f{i}": ["x", f"b{i}"] for i in range(6)
    }  # one fighter in every fight: no fighter fold can train
    code, *_ = _train(monkeypatch, tmp_path, athletes)
    assert code == 1 and not list((tmp_path / "out").glob("lr-*"))
    pilot = json.loads((tmp_path / "out" / "pilot.json").read_text())
    assert any(s.startswith("fighter: incomplete audit predictions") for s in pilot["missing_minimums"])


def test_script_withholds_when_an_audit_fight_has_no_tracks(monkeypatch, tmp_path):
    import json

    athletes = {f"f{i}": [f"a{i}", f"b{i}"] for i in range(6)}
    code, *_ = _train(monkeypatch, tmp_path, athletes, drop_tracks=("f5",))
    assert code == 1 and not list((tmp_path / "out").glob("lr-*"))
    pilot = json.loads((tmp_path / "out" / "pilot.json").read_text())
    assert pilot["missing_minimums"] == ["missing tracks for audit windows"]


# ---------- label status counts audit windows only ----------


def test_proposal_labels_do_not_mark_audit_windows_as_labeled_or_count_toward_fights():
    from scripts import ufc_label_status as ls

    audit = {"windows": [{"id": "a:0", "fight": "a"}, {"id": "b:0", "fight": "b"}]}
    rows = [
        {"key": "a:0", "origin": "proposal", "fight": "a", "position": "clinch", "control": "A"},
        {"key": "b:0", "origin": "audit", "fight": "b", "position": "clinch", "control": "A"},
    ]
    table = {t["fight"]: t for t in ls.fight_table(audit, rows)}
    assert (table["a"]["labeled"], table["a"]["remaining"]) == (0, 1)
    assert (table["b"]["labeled"], table["b"]["remaining"]) == (1, 0)
    short_table = [{"fight": "a", "remaining": 3}, {"fight": "b", "remaining": 5}]
    assert ls.need_fights(short_table, rows, 2, lambda r: r["position"] != "apart") == (["a"], 1)
