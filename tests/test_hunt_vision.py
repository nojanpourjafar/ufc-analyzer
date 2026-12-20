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
