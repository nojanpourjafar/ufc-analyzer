import pickle

import numpy as np
import pytest

from scripts import ufc_containment as containment


def test_score_rejects_legacy_cache(tmp_path, monkeypatch):
    item = {"fight_id": next(iter(containment.CONTACT)), "live": [(0, 150)]}
    (tmp_path / f"f_{item['fight_id']}.pkl").write_bytes(pickle.dumps(item))
    monkeypatch.setattr(containment, "load_index", lambda path: [item])

    def unexpected_call(*args):
        pytest.fail("Legacy cache reached deserialization or replay")

    monkeypatch.setattr(pickle, "load", unexpected_call)
    monkeypatch.setattr(containment, "replay", unexpected_call)
    with pytest.raises(ValueError, match="Legacy pickle.*record"):
        containment.score(tmp_path)


def test_cache_round_trip(tmp_path):
    path = tmp_path / "f_42.npz"
    box = np.array([10.123456789, 20, 30, 40], dtype=np.float64)
    joints = np.arange(51, dtype=np.float32).reshape(17, 3)
    frames = [(3.0, b"first", [(box, joints, 0.85), (box + 1, joints + 1, 0.5)])]
    frames.append((6.0, b"second", []))
    frames.append((7.0, b"third", [(box, joints, 0.75)]))
    metadata = {"fight": "42", "boxes": [box.tolist()] * 2, "live": [[0, 150]]}
    containment._save_cache(path, dict(metadata, frames=frames))

    with np.load(path, allow_pickle=False) as archive:
        assert all(archive[key].dtype.kind in "uifV" for key in archive.files)
    loaded = containment._load_cache(path)
    assert {key: loaded[key] for key in metadata} == metadata
    for (time, jpg, found), (expected_time, expected_jpg, expected_found) in zip(
        loaded["frames"], frames, strict=True
    ):
        assert (time, jpg) == (expected_time, expected_jpg)
        for (b, j, s), (expected_b, expected_j, expected_s) in zip(found, expected_found, strict=True):
            np.testing.assert_array_equal(b, expected_b)
            np.testing.assert_array_equal(j, expected_j)
            assert s == expected_s
