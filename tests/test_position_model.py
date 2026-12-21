"""Code checks on synthetic windows. The fixtures test the code; they are never evidence about fights."""

import json

import numpy as np
import pytest

from scripts import ufc_train_position as train
from ufc_analyzer.vision import contact_features as cf
from ufc_analyzer.vision import gates
from ufc_analyzer.vision.position_model import Matrix, PositionModel, read_labels
from ufc_analyzer.vision.types import Body, ContactRegion, Tracks


def body(box, conf=0.9):
    x, y, w, h = box
    joints = np.stack([np.full(17, x + w / 2), y + h * np.linspace(0, 1, 17), np.full(17, conf)], axis=1)
    return Body("tracked", box, joints, conf)


def scene(kind, top, t):
    """kind: apart, clinch or ground. top: 0 or 1, the fighter higher on screen when on the ground."""
    if kind == "apart":
        return Tracks(t, (body((100, 40, 80, 200)), body((400, 40, 80, 200))), False)
    if kind == "clinch":
        region = ContactRegion((200, 40, 160, 220), t - 1, 2, (0, 1))
        return Tracks(t, (body((200, 40, 90, 210)), body((270, 50, 90, 210))), False, region)
    region = ContactRegion((100, 180, 420, 110), t - 1, 2, (0, 1))
    high, low = body((100, 175, 220, 60)), body((250, 225, 220, 60))
    return Tracks(t, (high, low) if top == 0 else (low, high), False, region)


def window(kind, top, t1):
    return [scene(kind, top, t1 - 4 + 0.5 * k) for k in range(1, 9)]


def fixture(fights=6, per_fight=60, seed=3):
    rng = np.random.default_rng(seed)
    labels, tracks = [], {}
    for f in range(fights):
        fid, seq = f"f{f}", []
        for k in range(per_fight):
            t1 = 10.0 + 3 * k
            kind = ["apart", "clinch", "ground"][int(rng.integers(3))]
            top = int(rng.integers(2))
            seq += window(kind, top, t1)
            labels.append(
                {
                    "id": f"{f:02d}{k:030d}",
                    "key": f"{fid}:{t1 - 3:g}",
                    "fight": fid,
                    "t0": t1 - 3,
                    "t1": t1,
                    "origin": "audit" if rng.random() < 0.5 else "proposal",
                    "position": kind,
                    "control": "none" if kind != "ground" else "AB"[top],
                    "blind": False,
                    "source": "person",
                }
            )
        tracks[fid] = seq
    return labels, tracks


def matrix(labels, tracks):
    parts = [cf.window_features(tracks[r["fight"]], r["t1"]) for r in labels]
    return Matrix(*(np.array(x) for x in zip(*parts)))


def swap_tracks(tracks):
    """The same footage with the two slots exchanged."""
    from ufc_analyzer.vision.types import ContactRegion, Tracks

    def flip(contact):
        if contact is None or contact.identity is None:
            return contact
        a, b = contact.identity
        return ContactRegion(contact.box, contact.since, contact.members, (1 - b, 1 - a))

    return [Tracks(t.t, (t.bodies[1], t.bodies[0]), t.cut, flip(t.contact)) for t in tracks]


def test_swapping_fighters_swaps_features_exactly():
    for kind in ("apart", "clinch", "ground"):
        seq = window(kind, 0, 20.0)
        shared, a, b, has = cf.window_features(seq, 20.0)
        s2, a2, b2, _ = cf.window_features(swap_tracks(seq), 20.0)
        assert has and np.array_equal(shared, s2) and np.array_equal(a, b2) and np.array_equal(b, a2)


def test_window_without_tracks_has_no_data():
    shared, a, b, has = cf.window_features(window("apart", 0, 20.0), 50.0)
    assert not has and not shared.any() and not a.any() and not b.any()


def test_trained_model_swap_symmetry_and_save_load(tmp_path):
    labels, tracks = fixture()
    m = matrix(labels, tracks)
    pos = [r["position"] for r in labels]
    ctrl = [r["control"] for r in labels]
    model = PositionModel(seed=1).fit(m, pos, ctrl)
    swapped = Matrix(m.shared, m.b, m.a, m.has_data)
    assert np.allclose(model.position_probs(m), model.position_probs(swapped), atol=1e-12)
    p, q = model.control_probs(m), model.control_probs(swapped)
    assert np.allclose(p[:, 0], q[:, 1], atol=1e-12) and np.allclose(p[:, 2], q[:, 2], atol=1e-12)
    predicted, _, _ = model.predict(m)
    assert (
        np.mean([a == b for a, b in zip(predicted, pos)]) > 0.9
    )  # the code can learn a trivially separable fixture
    model.save(tmp_path, {"classes": []}, "abc")
    again = PositionModel.load(tmp_path)
    assert np.allclose(again.position_probs(m), model.position_probs(m))
    assert json.loads((tmp_path / "model.json").read_text())["data_hash"] == "abc"


def test_lost_identity_forces_no_control_and_missing_data_no_position():
    labels, tracks = fixture(fights=3, per_fight=30)
    m = matrix(labels, tracks)
    model = PositionModel(seed=1).fit(m, [r["position"] for r in labels], [r["control"] for r in labels])
    shared = m.shared.copy()
    shared[:, cf.SHARED.index("identity_known_frac")] = 0.0
    has = m.has_data.copy()
    has[0] = False
    pos, ctrl, _ = model.predict(Matrix(shared, m.a, m.b, has))
    assert pos[0] is None and ctrl[0] is None
    contact_windows = [c for p, c, s in zip(pos, ctrl, shared) if p not in (None, "apart") and s[0] > 0]
    assert contact_windows and all(c is None for c in contact_windows)


def test_confident_apart_prediction_abstains_on_lost_contact():
    m = Matrix(*(np.array([v]) for v in cf.window_features(window("apart", 0, 20), 20)))
    model = PositionModel().fit(m, ["apart"], ["none"])
    model.threshold = 0.9
    assert model.predict(m)[1] == ["none"]
    m.shared[0, cf.SHARED.index("contact_frac")] = 0.25
    assert m.shared[0, cf.SHARED.index("identity_known_frac")] == 0
    pos, ctrl, conf = model.predict(m)
    assert pos == ["apart"] and conf[0] >= model.threshold
    assert ctrl == [None]


@pytest.mark.parametrize("protocol", ["fight", "fighter"])
def test_lost_contacts_predicted_apart_cannot_pass_g1(protocol):
    apart, a, b = [
        cf.window_features(window(p, top, 20), 20) for p, top in (("apart", 0), ("ground", 0), ("ground", 1))
    ]
    lost = (apart[0].copy(), *apart[1:])
    lost[0][cf.SHARED.index("contact_frac")] = 0.25
    examples = [("apart", "none", apart), ("ground", "A", a), ("ground", "B", b)]
    # Each fight has 20 clear tops, 20 lost contacts and enough true apart windows to pass position F1.
    audit = examples[:1] * 60 + examples[1:] * 10 + [("ground", "none", lost)] * 20
    athletes = {f: [f, f + "b"] for f in ("f0", "f1", "f2", "f3", "f4")}
    rows, features = [], []
    for fight in athletes:
        for origin, cases in (("proposal", examples), ("audit", audit)):
            for position, control, feature in cases:
                rows.append({"fight": fight, "origin": origin, "position": position, "control": control})
                features.append(feature)
    m = Matrix(*(np.array(x) for x in zip(*features)))
    pred = gates.cross_predict(rows, m, athletes, protocol)
    assert pred["model"].count("apart") == 400
    score = gates.score_protocol(rows, pred, gates.pilot_minimums(rows)[1], draws=5)
    assert gates.g1_contact(score) == {"position_macro_f1": True, "control_accuracy": False, "joint": True}
    assert score["control"] == {"n": 200, "accuracy": 1.0, "coverage": 0.5, "joint": 1.0}


def test_read_labels_applies_undo_and_drops_blind_repeats(tmp_path):
    row = {"id": "1", "key": "w", "position": "clinch", "control": "none", "source": "person", "blind": False}
    rows = [
        row,
        {**row, "id": "2", "key": "x"},
        {"id": "3", "undo": "2"},
        {**row, "id": "4", "key": "r:w", "blind": True},
        {**row, "id": "5", "key": "y", "source": "proposal"},
    ]
    path = tmp_path / "c.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    assert [r["id"] for r in read_labels(path)] == ["1"]
    assert read_labels(tmp_path / "none.jsonl") == []


def run(monkeypatch, tmp_path, labels, tracks, athletes):
    monkeypatch.setattr(train, "load_all", lambda index: tracks)
    (tmp_path / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in labels))
    index = [{"fight_id": f, "athlete_ids": a} for f, a in athletes.items()]
    (tmp_path / "index.json").write_text(json.dumps(index))
    return train.main(
        ["--labels", str(tmp_path / "labels.jsonl"), "--videos", str(tmp_path / "index.json"), "--out", str(tmp_path / "out"), "--draws", "50"]
    )  # fmt: skip


def test_script_refuses_without_pilot_minimums(monkeypatch, tmp_path, capsys):
    labels, tracks = fixture(fights=2, per_fight=10)
    assert run(monkeypatch, tmp_path, labels, tracks, {"f0": ["a", "b"], "f1": ["c", "d"]}) == 1
    out = capsys.readouterr().out
    assert "Missing pilot minimums" in out and "audit contacts" in out
    assert not list((tmp_path / "out").glob("lr-*"))  # no model, only the pilot counts


def test_script_end_to_end(monkeypatch, tmp_path):
    labels, tracks = fixture(fights=6, per_fight=150)
    athletes = {
        "f0": ["a", "b"],
        "f1": ["a", "c"],
        "f2": ["d", "e"],
        "f3": ["f", "g"],
        "f4": ["h", "i"],
        "f5": ["j", "k"],
    }
    assert run(monkeypatch, tmp_path, labels, tracks, athletes) == 0
    (folder,) = (tmp_path / "out").glob("lr-*")
    report = json.loads((folder / "report.json").read_text())
    assert set(report["protocols"]) == {"fight", "fighter"}
    fight = report["protocols"]["fight"]
    assert set(fight["per_fight"]) == set(athletes) and fight["position_macro_f1"] > 0.9
    assert report["protocols"]["fighter"]["n"] > 0 and (folder / "model_card.md").exists()
    assert PositionModel.load(folder).position is not None


def test_threshold_and_folds_never_see_audit_rows(tmp_path):
    seen = []
    real = train.gates._inner_threshold
    train.gates._inner_threshold = lambda m, pos, ctl, inner, c, seed: seen.append(inner) or 0.5
    try:
        rows = [{"fight": f"f{i % 3}", "origin": "audit" if i % 2 else "proposal"} for i in range(12)]
        position = ["clinch", "clinch", "ground", "ground"] * 3
        assert train.fold_threshold(None, position, [None] * 12, rows, list(range(12))) == 0.5
    finally:
        train.gates._inner_threshold = real
    used = {i for a, b in seen[0] for i in a + b}
    assert used and all(rows[i]["origin"] != "audit" for i in used)


def test_label_backup_is_once_a_day_and_never_overwritten(tmp_path):
    f = tmp_path / "contact.jsonl"
    f.write_text("one\n")
    train.backup(f)
    f.write_text("one\ntwo\n")
    train.backup(f)
    (kept,) = (tmp_path / "backups").iterdir()
    assert kept.read_text() == "one\n" and f.read_text() == "one\ntwo\n"


def test_load_checks_columns_not_the_declared_feature_list(tmp_path):
    labels, tracks = fixture()
    m = matrix(labels, tracks)
    model = PositionModel(seed=1).fit(m, [r["position"] for r in labels], [r["control"] for r in labels])
    model.save(tmp_path, {"features": [cf.SHARED[:1]]}, "abc")  # a caller's claim must not be stored
    blob = json.loads((tmp_path / "model.json").read_text())
    assert blob["features"] == [*cf.SHARED, *cf.FIGHTER]
    assert blob["columns"] == [len(cf.SHARED), len(cf.FIGHTER)]
    PositionModel.load(tmp_path)
    blob["columns"] = [len(cf.SHARED) - 1, len(cf.FIGHTER)]
    (tmp_path / "model.json").write_text(json.dumps(blob))
    with pytest.raises(ValueError, match="columns"):
        PositionModel.load(tmp_path)


def test_exported_model_uses_only_proposals(monkeypatch, tmp_path):
    labels, tracks = fixture(fights=6, per_fight=150)
    athletes = {f: [f, f + "b"] for f in tracks}
    assert run(monkeypatch, tmp_path, labels, tracks, athletes) == 0
    (folder,) = (tmp_path / "out").glob("lr-*")
    model = PositionModel.load(folder)
    proposals = [r for r in labels if r["origin"] == "proposal"]
    assert np.allclose(model.px_mean[: len(cf.SHARED)], matrix(proposals, tracks).shared.mean(0))


@pytest.mark.parametrize("protocol", ["fight", "fighter"])
def test_tied_controls_cannot_pass_g1(protocol):
    apart, ground = [cf.window_features(window(p, 0, 20), 20) for p in ("apart", "ground")]
    tied = (ground[0], np.zeros_like(ground[1]), np.zeros_like(ground[2]), True)
    athletes = {f: [f, f + "b"] for f in ("f0", "f1", "f2", "f3", "f4")}
    rows, features = [], []
    for fight in athletes:
        rows.append({"fight": fight, "origin": "proposal", "position": "apart", "control": "none"})
        features.append(apart)
        for origin in (["proposal"] * 3 if fight in ("f0", "f1") else []) + ["audit"] * 40:
            rows.append({"fight": fight, "origin": origin, "position": "ground", "control": "A"})
            features.append(tied)
    m = Matrix(*(np.array(x) for x in zip(*features)))
    pred = gates.cross_predict(rows, m, athletes, protocol)
    score = gates.score_protocol(rows, pred, ["ground"], draws=5)
    assert score["control"]["n"] == 200
    assert score["control"]["coverage"] == 0
    assert gates.g1_contact(score)["control_accuracy"] is False


def test_mirrored_controls_abstain_only_on_tied_winners():
    shared, a, b, has = cf.window_features(window("ground", 0, 20), 20)
    m = Matrix(*(np.array([x] * 3) for x in (shared, a, b, has)))
    model = PositionModel().fit(m, ["ground"] * 3, ["A"] * 3)
    # Scores are d, -d and -1. The second pair is separated only by roundoff.
    model.control[:] = 0
    model.control[0], model.control[-1] = model.cd_std[0], -1
    m.a[:, 0] = m.b[:, 0] + [0, 1e-13, 1]
    assert model.predict(m)[1] == [None, None, "A"]
    assert model.predict(Matrix(m.shared, m.b, m.a, m.has_data))[1] == [None, None, "B"]
    model.control[-1] = 1
    assert model.predict(m)[1] == ["none", "none", None]


def test_replaced_audit_footage_withholds_gate(monkeypatch, tmp_path, capsys):
    from scripts.ufc_windows import Tracked

    labels, tracks = fixture(fights=7, per_fight=150)
    for row in labels:
        row["sha256"] = "s" + row["fight"]
    tracked = Tracked(tracks)
    tracked.shas = {f: "s" + f for f in tracks}
    tracked.shas["f6"] = "REPLACED"
    athletes = {f: [f, f + "b"] for f in tracks}
    assert run(monkeypatch, tmp_path, labels, tracked, athletes) == 1
    assert not list((tmp_path / "out").glob("lr-*"))
    pilot = json.loads((tmp_path / "out/pilot.json").read_text())
    assert pilot["labels"] == 900 and "protocols" not in pilot
    assert pilot["fights_with_replaced_audit_footage"] == ["f6"]
    assert "f6" in capsys.readouterr().out
