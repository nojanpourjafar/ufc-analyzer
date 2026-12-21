from scripts import ufc_label_status as ls
from scripts import ufc_windows as uw
from tests.test_label_status import build


def test_apart_none_labels_do_not_count_toward_control_fights(tmp_path):
    # the first row is undone by the helper; fight a has only an apart window, fight b a clear contact
    path, audit = build(
        tmp_path, [("c", 9, "clinch", "A", 0), ("a", 1, "apart", "none", 1), ("b", 0, "clinch", "A", 2)]
    )
    control = ls.status(path, audit)["need_fights"]["control"]
    assert control["short"] == 3  # 4 fights needed, only b counts
    assert "a" in control["fights"]


def test_load_tracks_without_live_intervals_is_none_not_a_crash():
    assert uw.load_tracks({"sha256": "x", "boxes": [[0, 0, 9, 9]] * 2}) is None


def _fitted_model():
    import numpy as np

    from ufc_analyzer.vision import contact_features as cf
    from ufc_analyzer.vision.position_model import Matrix, PositionModel

    rng = np.random.default_rng(0)
    n, s, f = 120, len(cf.SHARED), len(cf.FIGHTER)
    shared = rng.normal(size=(n, s))
    pos = np.where(shared[:, 0] > 0.3, "apart", np.where(shared[:, 0] < -0.3, "clinch", "ground"))
    ctrl = rng.choice(["A", "B", "none"], n).tolist()
    shared[:, cf.SHARED.index("identity_known_frac")] = 1.0
    m = Matrix(shared, rng.normal(size=(n, f)), rng.normal(size=(n, f)), np.ones(n, bool))
    return m, PositionModel().fit(m, pos.tolist(), ctrl)


def test_apart_prediction_abstains_on_control_when_below_threshold():
    m, model = _fitted_model()
    model.threshold = 2.0  # nothing can be confident enough
    positions, controls, _ = model.predict(m)
    assert "apart" in positions
    assert all(c is None for c in controls)


def test_macro_f1_counts_a_class_the_model_invents():
    from ufc_analyzer.vision.gates import macro_f1

    truth = ["clinch"] * 4 + ["ground"] * 4
    pred = ["clinch"] * 4 + ["ground"] * 4
    assert macro_f1(truth, pred) == 1.0
    pred[0] = "back"  # an invented class scores 0 F1 and must drag the average down
    assert macro_f1(truth, pred) < macro_f1(truth, ["clinch"] * 3 + ["ground"] * 5)
