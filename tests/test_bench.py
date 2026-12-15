"""Benchmarks use only earlier rounds and keep test labels out of model selection."""

import numpy as np
import pandas as pd
import pytest

from ufc_analyzer import inplay_bench as bench


def test_bayes_uses_elo_prior_and_corner_symmetry():
    train = np.array([[0, 1, 2], [0, -1, 4], [20, -1, 3]], float)
    v = np.array([[0, 1, 1], [0, -1, 1], [0, 0, 5], [400, 1, 8]])
    result = bench.bayes(train, [1, 0, 1], v)
    np.testing.assert_allclose(result, [7 / 12, 5 / 12, 0.5, 10 / 11])
    np.testing.assert_allclose(bench.bayes(train, [1, 0, 1], -v), 1 - result)


def rows():
    data = []
    for year in (2023, 2024, 2025, 2026, 2027):
        for n in [1, 2]:
            data.append(
                [str(year) + "-03-01", str(year), "A", "B", n, np.array([12.0, float(n), 1.0]), int(n == 2)]
            )
    return pd.DataFrame(data, columns=["date", "event", "a", "b", "n", "x", "y"])


def test_sequence_boundaries():
    d = rows()
    a = bench.prefixes(d, np.ones(3))
    np.testing.assert_array_equal(a[0, 0], d.x[0])
    assert not a[0, 1:].any()
    np.testing.assert_array_equal(a[1, :2], np.stack(d.x.iloc[:2]))
    assert not a[2, 1:].any()
    with pytest.raises(ValueError, match="missing or duplicate"):
        bench.prefixes(d.iloc[1:], np.ones(3))


def test_only_allowed_validation_year(tmp_path, monkeypatch):
    data = rows()

    def missing(name):
        raise ModuleNotFoundError(name)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench, "dataset", lambda: data)
    monkeypatch.setattr(bench, "import_module", missing)
    result = bench.benchmark()
    assert result["training_rows"] == result["validation_rows"] == 2
    assert set(result["models"]) == {"ridge", "bayes"}
    assert "torch" in result["unavailable"]
    data.loc[~data.date.str[:4].isin(["2023", "2025"]), "y"] = 0
    assert bench.benchmark() == result
