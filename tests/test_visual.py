import numpy as np
import pytest


def test_loop_and_bone_lengths():
    pytest.importorskip("PIL")
    from scripts.ufc_visual import frame, poses

    assert frame(11.9) == frame(0)
    np.testing.assert_array_equal(poses(12), poses(0))
    frames = np.array([poses(t) for t in np.arange(0, 12, 1 / 30)])
    assert frames.shape == (360, 2, 15, 2)
    for chain in ([0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]):
        lengths = np.linalg.norm(np.diff(frames[:, :, chain], axis=2), axis=-1)
        np.testing.assert_allclose(lengths - lengths[0], 0, atol=1e-8)
