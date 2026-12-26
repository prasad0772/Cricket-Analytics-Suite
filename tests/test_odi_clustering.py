"""Unit tests for ODI career batting clustering."""

from __future__ import annotations

import numpy as np

from cricket_analytics.odi_clustering import hopkins_statistic, run_odi_clustering


def test_hopkins_statistic_detects_clusters() -> None:
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=0.0, scale=0.1, size=(30, 3))
    c2 = rng.normal(loc=5.0, scale=0.1, size=(30, 3))
    data = np.vstack([c1, c2])
    assert hopkins_statistic(data, trials=10, seed=42) > 0.75


def test_run_odi_clustering_reproducible() -> None:
    m1 = run_odi_clustering(save_artifacts=False)
    m2 = run_odi_clustering(save_artifacts=False)
    assert m1 == m2
    assert m1["dendrogram_features"] == ["Ave", "BF", "SR"]
    assert m1["players_count"] == 79
