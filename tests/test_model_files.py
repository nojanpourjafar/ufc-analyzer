"""Saved models carry only allow-listed features; a "full" run cannot pass without video decoding."""

import importlib
import json
import os

import pytest

from tests.test_position_model import fixture, matrix
from ufc_analyzer.vision.contact_features import FIGHTER, SHARED
from ufc_analyzer.vision.position_model import PositionModel


def _saved(tmp_path, config):
    labels, tracks = fixture()
    m = matrix(labels, tracks)
    model = PositionModel(seed=1).fit(m, [r["position"] for r in labels], [r["control"] for r in labels])
    model.save(tmp_path, config, "abc")
    return tmp_path


def test_load_accepts_allow_listed_features(tmp_path):
    folder = _saved(tmp_path, {"features": [SHARED, FIGHTER]})
    assert PositionModel.load(folder).position is not None
    assert set(json.loads((folder / "model.json").read_text())["features"]) == {*SHARED, *FIGHTER}


@pytest.mark.parametrize("name", ["odds_gap", "mobilenet_0", "fighter_name"])
def test_load_rejects_unknown_feature(tmp_path, name):
    folder = _saved(tmp_path, {})
    path = folder / "model.json"
    blob = json.loads(path.read_text())
    blob["features"].append(name)
    path.write_text(json.dumps(blob))
    with pytest.raises(ValueError, match=name):
        PositionModel.load(folder)


def test_load_rejects_model_without_feature_names(tmp_path):
    folder = _saved(tmp_path, {})
    path = folder / "model.json"
    blob = json.loads(path.read_text())
    del blob["features"]
    path.write_text(json.dumps(blob))
    with pytest.raises(ValueError, match="allow-list"):
        PositionModel.load(folder)


def test_video_decoding_available():
    """Set UFC_FULL=1 (see docs/MODEL_CARD.md) to make a missing cv2 a failure instead of a skip."""
    try:
        importlib.import_module("cv2")
    except ImportError:
        pass
    else:
        return
    reason = "cv2 missing: the video decode tests are being skipped; install with `pip install -e .[vision]`"
    if os.environ.get("UFC_FULL"):
        pytest.fail(reason)
    pytest.skip(reason)
