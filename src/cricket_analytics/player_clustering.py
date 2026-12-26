"""Cricket-rule-compliant IPL player statistics and scaled K-Means clustering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from cricket_analytics.config import (
    ALL_ROUNDERS_PATH,
    BATSMEN_CLUSTERS_PATH,
    BOWLER_DISMISSAL_TYPES,
    BOWLERS_CLUSTERS_PATH,
    COLOR_PALETTE,
    FIGURES_DIR,
    ILLEGAL_DELIVERY_EXTRAS,
    IPL_BALL_BY_BALL_PATH,
    IPL_CLUSTERING_METRICS_PATH,
    IPL_PLAYER_PATH,
    MIN_BATTER_BALLS,
    MIN_BOWLER_OVERS,
    NON_BOWLER_EXTRAS,
    RANDOM_STATE,
    WELL_ROUNDED_TEAM_PATH,
    ensure_output_dirs,
)

matplotlib.use("Agg")

BATSMEN_CLUSTER_FEATURES: tuple[str, ...] = (
    "Runs",
    "Strike_Rate",
    "Runs_Per_Innings",
    "Boundary_Pct",
)
BOWLERS_CLUSTER_FEATURES: tuple[str, ...] = (
    "Overs",
    "Econ_Rate",
    "Wickets",
    "Dot_Ball_Pct",
)


def load_and_clean_ipl_data(
    ball_by_ball_path: Path = IPL_BALL_BY_BALL_PATH,
    player_path: Path = IPL_PLAYER_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load IPL ball-by-ball and player metadata with clean types and no Super Overs."""
    players = pd.read_csv(player_path)
    unnamed_cols = [c for c in players.columns if c.startswith("Unnamed:")]
    drop_cols = [c for c in ["Is_Umpire", *unnamed_cols] if c in players.columns]
    players_clean = players.drop(columns=drop_cols).copy()
    for col in ("Player_Name", "Batting_Hand", "Bowling_Skill", "DOB", "Country"):
        if col in players_clean.columns:
            players_clean[col] = players_clean[col].astype("string").str.strip()

    bbb = pd.read_csv(ball_by_ball_path, low_memory=False)
    # Exclude Super Overs (innings 3 & 4) so career rates reflect standard T20 play
    bbb = bbb[bbb["Innings_Id"].isin([1, 2])].copy()

    bbb["Extra_Type"] = bbb["Extra_Type"].fillna("").astype(str).str.strip().str.lower()
    bbb["Dissimal_Type"] = bbb["Dissimal_Type"].fillna("").astype(str).str.strip().str.lower()
    bbb["Batsman_Scored"] = (
        pd.to_numeric(bbb["Batsman_Scored"], errors="coerce").fillna(0).astype(int)
    )
    bbb["Extra_Runs"] = pd.to_numeric(bbb["Extra_Runs"], errors="coerce").fillna(0).astype(int)
    bbb["Player_dissimal_Id"] = pd.to_numeric(bbb["Player_dissimal_Id"], errors="coerce")

    return bbb, players_clean


def compute_batsmen_stats(
    bbb: pd.DataFrame,
    players: pd.DataFrame,
    min_balls: int = MIN_BATTER_BALLS,
) -> pd.DataFrame:
    """Compute vectorized, cricket-rule-compliant IPL batting statistics.

    - Wides do NOT count as balls faced by the striker.
    - No-balls DO count as balls faced by the striker.
    - ``retired hurt`` is excluded from dismissal count when computing batting average.
    """
    df = bbb.copy()
    df["is_ball_faced"] = (df["Extra_Type"] != "wides").astype(int)
    df["is_four"] = (df["Batsman_Scored"] == 4).astype(int)
    df["is_six"] = (df["Batsman_Scored"] == 6).astype(int)
    df["is_dot_bat"] = ((df["is_ball_faced"] == 1) & (df["Batsman_Scored"] == 0)).astype(int)

    batting = (
        df.groupby("Striker_Id", as_index=False)
        .agg(
            Runs=("Batsman_Scored", "sum"),
            Balls_Faced=("is_ball_faced", "sum"),
            Innings=("Match_Id", "nunique"),
            Fours=("is_four", "sum"),
            Sixes=("is_six", "sum"),
            Dot_Balls=("is_dot_bat", "sum"),
        )
        .rename(columns={"Striker_Id": "Player_Id"})
    )

    dismissed = df[
        df["Player_dissimal_Id"].notna()
        & (df["Dissimal_Type"] != "")
        & (df["Dissimal_Type"] != "retired hurt")
    ].copy()
    dismissed["Player_Id"] = dismissed["Player_dissimal_Id"].astype(int)
    dismissal_counts = (
        dismissed.groupby("Player_Id", as_index=False).size().rename(columns={"size": "Dismissals"})
    )

    batting = batting.merge(dismissal_counts, on="Player_Id", how="left")
    batting["Dismissals"] = batting["Dismissals"].fillna(0).astype(int)
    batting = batting[batting["Balls_Faced"] >= min_balls].copy()

    batting["Strike_Rate"] = (batting["Runs"] * 100.0 / batting["Balls_Faced"]).round(2)
    batting["Runs_Per_Innings"] = (batting["Runs"] / batting["Innings"]).round(2)
    batting["Batting_Avg"] = np.where(
        batting["Dismissals"] > 0,
        batting["Runs"] / batting["Dismissals"],
        batting["Runs"],
    ).round(2)
    batting["Boundary_Pct"] = (
        (batting["Fours"] + batting["Sixes"]) * 100.0 / batting["Balls_Faced"]
    ).round(2)
    batting["Dot_Ball_Pct"] = (batting["Dot_Balls"] * 100.0 / batting["Balls_Faced"]).round(2)

    cols = ["Player_Id", "Player_Name", "Batting_Hand", "DOB", "Country"]
    batting = batting.merge(players[cols], on="Player_Id", how="left")
    return batting.sort_values("Runs", ascending=False).reset_index(drop=True)


def compute_bowlers_stats(
    bbb: pd.DataFrame,
    players: pd.DataFrame,
    min_overs: int = MIN_BOWLER_OVERS,
) -> pd.DataFrame:
    """Compute vectorized, cricket-rule-compliant IPL bowling statistics.

    - Wides and no-balls do NOT count as legal deliveries bowled.
    - Byes, leg-byes, and penalty runs are NOT charged to the bowler.
    - Run outs, retired hurt, and obstructing the field are NOT credited to the bowler.
    """
    df = bbb.copy()
    df["is_legal_ball"] = (~df["Extra_Type"].isin(ILLEGAL_DELIVERY_EXTRAS)).astype(int)
    df["bowler_extra_runs"] = np.where(
        ~df["Extra_Type"].isin(NON_BOWLER_EXTRAS), df["Extra_Runs"], 0
    )
    df["bowler_runs_conceded"] = df["Batsman_Scored"] + df["bowler_extra_runs"]
    df["is_bowler_wicket"] = df["Dissimal_Type"].isin(BOWLER_DISMISSAL_TYPES).astype(int)
    df["is_dot_bowl"] = ((df["is_legal_ball"] == 1) & (df["bowler_runs_conceded"] == 0)).astype(int)

    bowling = (
        df.groupby("Bowler_Id", as_index=False)
        .agg(
            Runs_Conceded=("bowler_runs_conceded", "sum"),
            Legal_Balls=("is_legal_ball", "sum"),
            Innings=("Match_Id", "nunique"),
            Wickets=("is_bowler_wicket", "sum"),
            Dot_Balls=("is_dot_bowl", "sum"),
        )
        .rename(columns={"Bowler_Id": "Player_Id"})
    )

    bowling["Overs"] = (bowling["Legal_Balls"] / 6.0).round(2)
    bowling = bowling[bowling["Overs"] >= min_overs].copy()

    bowling["Econ_Rate"] = (bowling["Runs_Conceded"] * 6.0 / bowling["Legal_Balls"]).round(2)
    bowling["Bowling_Avg"] = np.where(
        bowling["Wickets"] > 0,
        (bowling["Runs_Conceded"] / bowling["Wickets"]).round(2),
        np.nan,
    )
    bowling["Bowling_SR"] = np.where(
        bowling["Wickets"] > 0,
        (bowling["Legal_Balls"] / bowling["Wickets"]).round(2),
        np.nan,
    )
    bowling["Dot_Ball_Pct"] = (bowling["Dot_Balls"] * 100.0 / bowling["Legal_Balls"]).round(2)

    cols = ["Player_Id", "Player_Name", "Bowling_Skill", "DOB", "Country"]
    bowling = bowling.merge(players[cols], on="Player_Id", how="left")
    bowling = bowling[bowling["Bowling_Skill"].notna()].copy()
    return bowling.sort_values("Wickets", ascending=False).reset_index(drop=True)


def evaluate_k_range(
    df: pd.DataFrame,
    features: tuple[str, ...],
    k_range: range = range(2, 9),
    random_state: int = RANDOM_STATE,
) -> tuple[list[dict[str, float]], StandardScaler, np.ndarray]:
    """Scale features with StandardScaler and evaluate K-Means across ``k_range``."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[list(features)])

    scores: list[dict[str, float]] = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = km.fit_predict(x_scaled)
        scores.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 3),
                "silhouette": round(float(silhouette_score(x_scaled, labels)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(x_scaled, labels)), 2),
            }
        )
    return scores, scaler, x_scaled


def _assign_batter_archetypes(df: pd.DataFrame) -> dict[int, str]:
    """Label batting clusters consistently from centroid z-scores."""
    stats = df.groupby("cluster")[["Runs", "Strike_Rate", "Runs_Per_Innings"]].mean()
    means = df[["Runs", "Strike_Rate", "Runs_Per_Innings"]].mean()
    stds = df[["Runs", "Strike_Rate", "Runs_Per_Innings"]].std().replace(0, 1.0)
    z = (stats - means) / stds

    labels: dict[int, str] = {}
    elite_id = int(z["Runs"].idxmax())
    labels[elite_id] = "Elite Volume Scorers"

    remaining = [int(i) for i in z.index if int(i) != elite_id]
    if remaining:
        aggr_id = max(remaining, key=lambda i: float(z.loc[i, "Strike_Rate"]))
        labels[aggr_id] = "Aggressive Power Hitters"
        remaining.remove(aggr_id)
    if remaining:
        anchor_id = max(remaining, key=lambda i: float(z.loc[i, "Runs_Per_Innings"]))
        labels[anchor_id] = "Consistent Anchors"
        remaining.remove(anchor_id)
    for idx in remaining:
        labels[idx] = "Developing / Support Batters"
    return labels


def _assign_bowler_archetypes(df: pd.DataFrame) -> dict[int, str]:
    """Label bowling clusters consistently from centroid z-scores."""
    stats = df.groupby("cluster")[["Wickets", "Overs", "Econ_Rate", "Dot_Ball_Pct"]].mean()
    means = df[["Wickets", "Overs", "Econ_Rate", "Dot_Ball_Pct"]].mean()
    stds = df[["Wickets", "Overs", "Econ_Rate", "Dot_Ball_Pct"]].std().replace(0, 1.0)
    z = (stats - means) / stds

    labels: dict[int, str] = {}
    strike_id = int(z["Wickets"].idxmax())
    labels[strike_id] = "Workhorse Wicket-Takers"

    remaining = [int(i) for i in z.index if int(i) != strike_id]
    if remaining:
        econ_id = min(remaining, key=lambda i: float(z.loc[i, "Econ_Rate"]))
        labels[econ_id] = "Economical Restrictors"
        remaining.remove(econ_id)
    if remaining:
        exp_id = max(remaining, key=lambda i: float(z.loc[i, "Econ_Rate"]))
        labels[exp_id] = "High-Variance / Death Options"
        remaining.remove(exp_id)
    for idx in remaining:
        labels[idx] = "Balanced Support Bowlers"
    return labels


def _min_max_norm(series: pd.Series) -> pd.Series:
    span = series.max() - series.min()
    if span == 0:
        return pd.Series(0.5, index=series.index)
    return (series - series.min()) / span


def build_well_rounded_team(
    batsmen: pd.DataFrame,
    bowlers: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select ranked top 5 batsmen, top 5 bowlers, and top 5 all-rounders without duplicates."""
    bat = batsmen.copy()
    bat["Bat_Score"] = (
        0.40 * _min_max_norm(bat["Runs"])
        + 0.35 * _min_max_norm(bat["Strike_Rate"])
        + 0.25 * _min_max_norm(bat["Runs_Per_Innings"])
    ).round(3)

    bowl = bowlers.copy()
    bowl["Bowl_Score"] = (
        0.40 * _min_max_norm(bowl["Wickets"])
        + 0.40 * (1.0 - _min_max_norm(bowl["Econ_Rate"]))
        + 0.20 * _min_max_norm(bowl["Dot_Ball_Pct"])
    ).round(3)

    all_rounders = bat.merge(
        bowl[["Player_Id", "Wickets", "Overs", "Econ_Rate", "Bowling_Skill", "Bowl_Score"]],
        on="Player_Id",
        how="inner",
    )
    all_rounders["All_Round_Score"] = (
        0.5 * all_rounders["Bat_Score"] + 0.5 * all_rounders["Bowl_Score"]
    ).round(3)
    all_rounders = all_rounders.sort_values("All_Round_Score", ascending=False).reset_index(
        drop=True
    )

    top_ar = all_rounders.head(5).copy()
    top_ar["Role"] = "All-Rounder"
    used_ids = set(top_ar["Player_Id"].tolist())

    top_bat = (
        bat[~bat["Player_Id"].isin(used_ids)].sort_values("Bat_Score", ascending=False).head(5)
    )
    top_bat = top_bat.copy()
    top_bat["Role"] = "Batsman"
    used_ids.update(top_bat["Player_Id"].tolist())

    top_bowl = (
        bowl[~bowl["Player_Id"].isin(used_ids)].sort_values("Bowl_Score", ascending=False).head(5)
    )
    top_bowl = top_bowl.copy()
    top_bowl["Role"] = "Bowler"

    squad = pd.concat(
        [
            top_bat[
                [
                    "Player_Id",
                    "Player_Name",
                    "Role",
                    "Country",
                    "Runs",
                    "Strike_Rate",
                    "Batting_Avg",
                ]
            ],
            top_ar[
                [
                    "Player_Id",
                    "Player_Name",
                    "Role",
                    "Country",
                    "Runs",
                    "Strike_Rate",
                    "Batting_Avg",
                    "Wickets",
                    "Econ_Rate",
                ]
            ],
            top_bowl[
                ["Player_Id", "Player_Name", "Role", "Country", "Wickets", "Overs", "Econ_Rate"]
            ],
        ],
        ignore_index=True,
    )
    return squad, all_rounders


def _plot_elbow_and_silhouette(
    bat_scores: list[dict[str, float]],
    bowl_scores: list[dict[str, float]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    panels = [
        (bat_scores, "Batsmen", axes[0, 0], axes[0, 1]),
        (bowl_scores, "Bowlers", axes[1, 0], axes[1, 1]),
    ]
    for scores, label, ax_inertia, ax_sil in panels:
        ks = [s["k"] for s in scores]
        inertias = [s["inertia"] for s in scores]
        sils = [s["silhouette"] for s in scores]
        ax_inertia.plot(ks, inertias, "o-", color=COLOR_PALETTE[0])
        ax_inertia.set_title(f"{label} — Elbow Method (Scaled Features)")
        ax_inertia.set_xlabel("Number of Clusters (k)")
        ax_inertia.set_ylabel("Inertia (WCSS)")
        ax_inertia.grid(alpha=0.3)

        ax_sil.plot(ks, sils, "o-", color=COLOR_PALETTE[3])
        ax_sil.set_title(f"{label} — Silhouette Score (Scaled Features)")
        ax_sil.set_xlabel("Number of Clusters (k)")
        ax_sil.set_ylabel("Silhouette Score")
        ax_sil.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_player_clusters(
    batsmen: pd.DataFrame,
    bowlers: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot ALL clusters ``0..k-1`` (fixing the original range(1, k) bug)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for cid in sorted(batsmen["cluster"].unique()):
        sub = batsmen[batsmen["cluster"] == cid]
        archetype = sub["archetype"].iloc[0]
        axes[0].scatter(
            sub["Strike_Rate"],
            sub["Runs"],
            s=70,
            alpha=0.85,
            color=COLOR_PALETTE[int(cid) % len(COLOR_PALETTE)],
            label=f"C{cid}: {archetype} (n={len(sub)})",
        )
    # Annotate a few standout players
    for _, row in batsmen.nlargest(6, "Runs").iterrows():
        axes[0].annotate(
            row["Player_Name"], (row["Strike_Rate"], row["Runs"]), fontsize=8, alpha=0.85
        )
    axes[0].set_title("IPL Batsmen Clusters (Scaled K-Means, All Clusters)")
    axes[0].set_xlabel("Strike Rate")
    axes[0].set_ylabel("Total Runs")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(alpha=0.3)

    for cid in sorted(bowlers["cluster"].unique()):
        sub = bowlers[bowlers["cluster"] == cid]
        archetype = sub["archetype"].iloc[0]
        axes[1].scatter(
            sub["Econ_Rate"],
            sub["Wickets"],
            s=70,
            alpha=0.85,
            color=COLOR_PALETTE[int(cid) % len(COLOR_PALETTE)],
            label=f"C{cid}: {archetype} (n={len(sub)})",
        )
    for _, row in bowlers.nlargest(6, "Wickets").iterrows():
        axes[1].annotate(
            row["Player_Name"], (row["Econ_Rate"], row["Wickets"]), fontsize=8, alpha=0.85
        )
    axes[1].set_title("IPL Bowlers Clusters (Scaled K-Means, All Clusters)")
    axes[1].set_xlabel("Economy Rate (Lower is Better)")
    axes[1].set_ylabel("Wickets (Bowler-Credited)")
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_ipl_clustering(
    k_batsmen: int = 4,
    k_bowlers: int = 4,
    min_balls: int = MIN_BATTER_BALLS,
    min_overs: int = MIN_BOWLER_OVERS,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run full IPL cleaning, scaled K-Means clustering, squad selection, and reporting."""
    ensure_output_dirs()
    bbb, players = load_and_clean_ipl_data()

    batsmen = compute_batsmen_stats(bbb, players, min_balls=min_balls)
    bowlers = compute_bowlers_stats(bbb, players, min_overs=min_overs)

    # Evaluate each group on its OWN scaled features (fixes copy-paste bug)
    bat_k_scores, _, bat_scaled = evaluate_k_range(batsmen, BATSMEN_CLUSTER_FEATURES)
    bowl_k_scores, _, bowl_scaled = evaluate_k_range(bowlers, BOWLERS_CLUSTER_FEATURES)

    km_bat = KMeans(n_clusters=k_batsmen, n_init=20, random_state=RANDOM_STATE)
    batsmen["cluster"] = km_bat.fit_predict(bat_scaled)
    bat_labels = _assign_batter_archetypes(batsmen)
    batsmen["archetype"] = batsmen["cluster"].map(bat_labels)

    km_bowl = KMeans(n_clusters=k_bowlers, n_init=20, random_state=RANDOM_STATE)
    bowlers["cluster"] = km_bowl.fit_predict(bowl_scaled)
    bowl_labels = _assign_bowler_archetypes(bowlers)
    bowlers["archetype"] = bowlers["cluster"].map(bowl_labels)

    squad, all_rounders = build_well_rounded_team(batsmen, bowlers)

    bat_sil = round(float(silhouette_score(bat_scaled, batsmen["cluster"])), 4)
    bowl_sil = round(float(silhouette_score(bowl_scaled, bowlers["cluster"])), 4)

    metrics: dict[str, Any] = {
        "matches_analyzed": int(bbb["Match_Id"].nunique()),
        "deliveries_analyzed": int(len(bbb)),
        "min_batter_balls": min_balls,
        "min_bowler_overs": min_overs,
        "batsmen_count": int(len(batsmen)),
        "bowlers_count": int(len(bowlers)),
        "all_rounders_count": int(len(all_rounders)),
        "batsmen_features": list(BATSMEN_CLUSTER_FEATURES),
        "bowlers_features": list(BOWLERS_CLUSTER_FEATURES),
        "batsmen_k": k_batsmen,
        "batsmen_silhouette": bat_sil,
        "batsmen_k_sweep": bat_k_scores,
        "batsmen_cluster_counts": {
            bat_labels[int(k)]: int(v)
            for k, v in batsmen["cluster"].value_counts().sort_index().items()
        },
        "bowlers_k": k_bowlers,
        "bowlers_silhouette": bowl_sil,
        "bowlers_k_sweep": bowl_k_scores,
        "bowlers_cluster_counts": {
            bowl_labels[int(k)]: int(v)
            for k, v in bowlers["cluster"].value_counts().sort_index().items()
        },
    }

    if save_artifacts:
        batsmen.to_csv(BATSMEN_CLUSTERS_PATH, index=False)
        bowlers.to_csv(BOWLERS_CLUSTERS_PATH, index=False)
        all_rounders.to_csv(ALL_ROUNDERS_PATH, index=False)
        squad.to_csv(WELL_ROUNDED_TEAM_PATH, index=False)
        IPL_CLUSTERING_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        _plot_elbow_and_silhouette(
            bat_k_scores, bowl_k_scores, FIGURES_DIR / "ipl_elbow_silhouette.png"
        )
        _plot_player_clusters(batsmen, bowlers, FIGURES_DIR / "ipl_player_clusters.png")

    return metrics
