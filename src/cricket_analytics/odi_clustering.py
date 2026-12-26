"""Modernized ODI career batting clustering (replaces Cricket_Model.ipynb.txt)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from cricket_analytics.config import (
    COLOR_PALETTE,
    FIGURES_DIR,
    ODI_CLUSTERS_PATH,
    ODI_CRICKET_PATH,
    ODI_METRICS_PATH,
    RANDOM_STATE,
    ensure_output_dirs,
)

matplotlib.use("Agg")

ODI_FEATURES: tuple[str, ...] = ("Mat", "Inns", "NO", "Runs", "Ave", "BF", "SR", "100", "50", "0")


def hopkins_statistic(x_scaled: np.ndarray, trials: int = 50, seed: int = RANDOM_STATE) -> float:
    """Estimate cluster tendency using the Hopkins statistic (values > 0.7 indicate clusters)."""
    rng = np.random.default_rng(seed)
    n_samples, n_features = x_scaled.shape
    sample_size = max(1, int(0.1 * n_samples))
    nbrs = NearestNeighbors(n_neighbors=2).fit(x_scaled)
    mins = np.min(x_scaled, axis=0)
    maxs = np.max(x_scaled, axis=0)

    scores: list[float] = []
    for _ in range(trials):
        idx = rng.choice(n_samples, size=sample_size, replace=False)
        uniform_pts = rng.uniform(mins, maxs, size=(sample_size, n_features))
        u_dist, _ = nbrs.kneighbors(uniform_pts, n_neighbors=1)
        w_dist, _ = nbrs.kneighbors(x_scaled[idx], n_neighbors=2)
        u_sum = float(np.sum(u_dist[:, 0]))
        w_sum = float(np.sum(w_dist[:, 1]))
        denom = u_sum + w_sum
        scores.append(u_sum / denom if denom > 0 else 0.5)
    return round(float(np.mean(scores)), 4)


def run_odi_clustering(
    data_path: Path = ODI_CRICKET_PATH,
    k_range: range = range(2, 8),
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run reproducible ODI batting clustering with scaled K-Means and Ward dendrogram."""
    ensure_output_dirs()
    df = pd.read_csv(data_path, encoding="ISO-8859-1")
    df["Player"] = df["Player"].astype(str).str.replace("\xa0", " ", regex=False).str.strip()

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[list(ODI_FEATURES)])

    hopkins = hopkins_statistic(x_scaled)
    sweep: list[dict[str, float]] = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km.fit_predict(x_scaled)
        sweep.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 3),
                "silhouette": round(float(silhouette_score(x_scaled, labels)), 4),
            }
        )

    best_entry = max(sweep, key=lambda item: item["silhouette"])
    best_k = int(best_entry["k"])

    km_best = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE)
    df["Cluster_ID"] = km_best.fit_predict(x_scaled)

    # Hierarchical clustering strictly on Ave, BF, SR (fixing old misleading "#SR,AVE" comment)
    ave_bf_sr_cols = ["Ave", "BF", "SR"]
    ave_bf_sr_idx = [ODI_FEATURES.index(c) for c in ave_bf_sr_cols]
    mergings = linkage(x_scaled[:, ave_bf_sr_idx], method="complete", metric="euclidean")

    metrics: dict[str, Any] = {
        "players_count": int(len(df)),
        "features": list(ODI_FEATURES),
        "hopkins_statistic": hopkins,
        "selected_k": best_k,
        "best_silhouette": best_entry["silhouette"],
        "k_sweep": sweep,
        "cluster_counts": {
            str(k): int(v) for k, v in df["Cluster_ID"].value_counts().sort_index().items()
        },
        "dendrogram_features": ave_bf_sr_cols,
    }

    if save_artifacts:
        df.to_csv(ODI_CLUSTERS_PATH, index=False)
        ODI_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        for cid in sorted(df["Cluster_ID"].unique()):
            sub = df[df["Cluster_ID"] == cid]
            axes[0].scatter(
                sub["SR"],
                sub["Ave"],
                s=75,
                alpha=0.85,
                color=COLOR_PALETTE[int(cid) % len(COLOR_PALETTE)],
                label=f"Cluster {cid} (n={len(sub)})",
            )
        for _, row in df.nlargest(6, "Runs").iterrows():
            axes[0].annotate(row["Player"].split(" (")[0], (row["SR"], row["Ave"]), fontsize=8)
        axes[0].set_title(f"ODI Batsmen Clusters (k={best_k}, Hopkins={hopkins})")
        axes[0].set_xlabel("Strike Rate")
        axes[0].set_ylabel("Batting Average")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        dendrogram(mergings, ax=axes[1], no_labels=True, color_threshold=0)
        axes[1].set_title("Hierarchical Dendrogram (Ave, BF, SR — Complete Linkage)")
        axes[1].set_xlabel("Players")
        axes[1].set_ylabel("Euclidean Distance (Standardized)")

        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "odi_clustering.png", dpi=150)
        plt.close(fig)

    return metrics
