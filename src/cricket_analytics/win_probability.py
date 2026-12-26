"""Live 2nd-innings IPL chase win-probability classifier and match thriller replays."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cricket_analytics.config import (
    BOWLER_DISMISSAL_TYPES,
    COLOR_PALETTE,
    FIGURES_DIR,
    ILLEGAL_DELIVERY_EXTRAS,
    IPL_BALL_BY_BALL_PATH,
    IPL_MATCH_PATH,
    IPL_TEAM_PATH,
    IPL_WIN_PROB_REPLAYS_PATH,
    MAX_T20_BALLS,
    RANDOM_STATE,
    WIN_PROB_METADATA_PATH,
    WIN_PROB_METRICS_PATH,
    WIN_PROB_MODEL_PATH,
    ensure_output_dirs,
)

matplotlib.use("Agg")

WP_NUMERIC_FEATURES: tuple[str, ...] = (
    "runs_needed",
    "balls_remaining",
    "wickets_in_hand",
    "current_run_rate",
    "required_run_rate",
    "rrr_crr_diff",
    "target",
)
WP_CATEGORICAL_FEATURES: tuple[str, ...] = ("batting_team", "bowling_team")
WP_FEATURE_COLUMNS: tuple[str, ...] = WP_CATEGORICAL_FEATURES + WP_NUMERIC_FEATURES


@dataclass(frozen=True)
class WinProbResult:
    """Structured output returned by :func:`predict_win_probability`."""

    batting_team: str
    bowling_team: str
    target: int
    current_score: int
    runs_needed: int
    balls_remaining: int
    wickets_in_hand: int
    current_run_rate: float
    required_run_rate: float
    batting_win_prob: float
    bowling_win_prob: float


def build_chase_dataset(
    ball_by_ball_path: Path = IPL_BALL_BY_BALL_PATH,
    match_path: Path = IPL_MATCH_PATH,
    team_path: Path = IPL_TEAM_PATH,
) -> pd.DataFrame:
    """Construct ball-by-ball 2nd-innings chase state table joined with match outcomes."""
    bbb = pd.read_csv(ball_by_ball_path, low_memory=False)
    matches = pd.read_csv(match_path)
    teams = pd.read_csv(team_path)
    team_name_map = dict(zip(teams["Team_Id"], teams["Team_Short_Code"], strict=False))

    # Exclude Super Overs, no-result, and Duckworth-Lewis matches for clean targets
    valid_matches = matches[
        (matches["IS_Result"] == 1)
        & (matches["IS_Superover"] == 0)
        & (matches["Is_DuckWorthLewis"] == 0)
        & matches["Match_Winner_Id"].notna()
    ].copy()
    valid_ids = set(valid_matches["Match_Id"].tolist())

    bbb = bbb[bbb["Match_Id"].isin(valid_ids) & bbb["Innings_Id"].isin([1, 2])].copy()
    bbb["Extra_Type"] = bbb["Extra_Type"].fillna("").astype(str).str.strip().str.lower()
    bbb["Dissimal_Type"] = bbb["Dissimal_Type"].fillna("").astype(str).str.strip().str.lower()
    bbb["Batsman_Scored"] = (
        pd.to_numeric(bbb["Batsman_Scored"], errors="coerce").fillna(0).astype(int)
    )
    bbb["Extra_Runs"] = pd.to_numeric(bbb["Extra_Runs"], errors="coerce").fillna(0).astype(int)
    bbb["total_runs_ball"] = bbb["Batsman_Scored"] + bbb["Extra_Runs"]
    bbb["is_legal_ball"] = (~bbb["Extra_Type"].isin(ILLEGAL_DELIVERY_EXTRAS)).astype(int)
    bbb["is_wicket"] = (
        bbb["Dissimal_Type"].isin(BOWLER_DISMISSAL_TYPES | {"run out", "obstructing the field"})
    ).astype(int)

    # Exact 1st-innings totals -> chase target
    inn1_totals = (
        bbb[bbb["Innings_Id"] == 1]
        .groupby("Match_Id", as_index=False)["total_runs_ball"]
        .sum()
        .rename(columns={"total_runs_ball": "inn1_total"})
    )
    inn1_totals["target"] = inn1_totals["inn1_total"] + 1

    chase = bbb[bbb["Innings_Id"] == 2].sort_values(["Match_Id", "Over_Id", "Ball_Id"]).copy()
    chase = chase.merge(inn1_totals[["Match_Id", "target"]], on="Match_Id", how="inner")
    chase = chase.merge(
        valid_matches[["Match_Id", "Match_Winner_Id", "Venue_Name", "Season_Id"]],
        on="Match_Id",
        how="inner",
    )

    chase["current_score"] = chase.groupby("Match_Id")["total_runs_ball"].cumsum()
    chase["balls_bowled"] = (
        chase.groupby("Match_Id")["is_legal_ball"].cumsum().clip(upper=MAX_T20_BALLS)
    )
    chase["wickets_lost"] = chase.groupby("Match_Id")["is_wicket"].cumsum().clip(upper=10)
    chase["balls_remaining"] = (MAX_T20_BALLS - chase["balls_bowled"]).clip(lower=0)
    chase["wickets_in_hand"] = (10 - chase["wickets_lost"]).clip(lower=0)
    chase["runs_needed"] = (chase["target"] - chase["current_score"]).clip(lower=0)

    chase["current_run_rate"] = np.where(
        chase["balls_bowled"] > 0, chase["current_score"] * 6.0 / chase["balls_bowled"], 0.0
    )
    chase["required_run_rate"] = np.where(
        chase["balls_remaining"] > 0,
        chase["runs_needed"] * 6.0 / chase["balls_remaining"],
        np.where(chase["runs_needed"] == 0, 0.0, 36.0),
    )
    chase["rrr_crr_diff"] = chase["required_run_rate"] - chase["current_run_rate"]
    chase["batting_team"] = chase["Team_Batting_Id"].map(team_name_map).fillna("UNK")
    chase["bowling_team"] = chase["Team_Bowling_Id"].map(team_name_map).fillna("UNK")
    chase["chasing_won"] = (chase["Team_Batting_Id"] == chase["Match_Winner_Id"]).astype(int)

    # Filter out post-win/already-ended rows where 0 balls remain or target reached
    chase = chase[
        (chase["balls_bowled"] >= 6) & (chase["balls_remaining"] > 0) & (chase["runs_needed"] > 0)
    ].copy()
    return chase.reset_index(drop=True)


def _make_wp_preprocessor(scale: bool) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(WP_CATEGORICAL_FEATURES),
            ),
            ("num", StandardScaler() if scale else "passthrough", list(WP_NUMERIC_FEATURES)),
        ]
    )


def _eval_classifier(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    preds = (probs >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(probs, 1e-6, 1 - 1e-6))), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
    }


def _build_ipl_replays(
    test_df: pd.DataFrame,
    model: Pipeline,
    n_matches: int = 8,
) -> list[dict[str, Any]]:
    # Pick exciting close games (fewest runs needed at end of chase)
    closeness = (
        test_df.groupby("Match_Id")
        .agg(
            min_needed=("runs_needed", "min"),
            batting_team=("batting_team", "first"),
            bowling_team=("bowling_team", "first"),
            target=("target", "first"),
            chasing_won=("chasing_won", "first"),
            venue=("Venue_Name", "first"),
            season=("Season_Id", "first"),
        )
        .sort_values("min_needed")
    )
    chosen_ids = closeness.head(n_matches).index.tolist()
    replays: list[dict[str, Any]] = []
    for mid in chosen_ids:
        sub = test_df[test_df["Match_Id"] == mid].sort_values("balls_bowled")
        sub_ov = sub.groupby("Over_Id", as_index=False).last().sort_values("Over_Id")
        if len(sub_ov) < 6:
            continue
        probs = model.predict_proba(sub_ov[list(WP_FEATURE_COLUMNS)])[:, 1]
        bat_tm = str(sub_ov["batting_team"].iloc[0])
        bowl_tm = str(sub_ov["bowling_team"].iloc[0])
        target = int(sub_ov["target"].iloc[0])
        won = int(sub_ov["chasing_won"].iloc[0])
        winner = bat_tm if won == 1 else bowl_tm
        replays.append(
            {
                "match_id": int(mid),
                "label": f"{bat_tm} chasing {target} vs {bowl_tm} (Winner: {winner})",
                "batting_team": bat_tm,
                "bowling_team": bowl_tm,
                "target": target,
                "winner": winner,
                "venue": str(sub_ov["Venue_Name"].iloc[0]),
                "points": [
                    {
                        "over": int(row["Over_Id"]),
                        "score": int(row["current_score"]),
                        "wickets": int(row["wickets_lost"]),
                        "runs_needed": int(row["runs_needed"]),
                        "batting_win_pct": round(float(p) * 100.0, 1),
                    }
                    for (_, row), p in zip(sub_ov.iterrows(), probs, strict=True)
                ],
            }
        )
    return replays


def train_win_probability(save_artifacts: bool = True) -> dict[str, Any]:
    """Train leakage-free 2nd-innings IPL chase win-probability classifiers."""
    ensure_output_dirs()
    chase = build_chase_dataset()
    x_all = chase[list(WP_FEATURE_COLUMNS)]
    y_all = chase["chasing_won"].to_numpy(dtype=int)
    groups = chase["Match_Id"].to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(x_all, y_all, groups=groups))
    overlap = len(set(groups[train_idx].tolist()) & set(groups[test_idx].tolist()))

    x_train, x_test = x_all.iloc[train_idx], x_all.iloc[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    g_train = groups[train_idx]
    test_df = chase.iloc[test_idx].copy()

    candidates = {
        "LogisticRegression": Pipeline(
            [
                ("preprocess", _make_wp_preprocessor(scale=True)),
                ("model", LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("preprocess", _make_wp_preprocessor(scale=False)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=180,
                        learning_rate=0.05,
                        max_depth=4,
                        min_samples_leaf=80,
                        l2_regularization=2.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    gkf = GroupKFold(n_splits=5)
    comparison: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Pipeline] = {}
    test_probs: dict[str, np.ndarray] = {}

    for name, pipe in candidates.items():
        cv = cross_validate(
            pipe,
            x_train,
            y_train,
            groups=g_train,
            cv=gkf,
            scoring=("roc_auc", "neg_log_loss"),
            n_jobs=-1,
        )
        pipe.fit(x_train, y_train)
        probs = pipe.predict_proba(x_test)[:, 1]
        fitted[name] = pipe
        test_probs[name] = probs
        comparison[name] = {
            "test": _eval_classifier(y_test, probs),
            "cv_roc_auc": round(float(cv["test_roc_auc"].mean()), 4),
            "cv_log_loss": round(float(-cv["test_neg_log_loss"].mean()), 4),
        }

    best_name = min(candidates.keys(), key=lambda n: comparison[n]["cv_log_loss"])
    best_model = fitted[best_name]
    replays = _build_ipl_replays(test_df, best_model, n_matches=8)
    team_codes = sorted(chase["batting_team"].unique().tolist())

    metrics = {
        "best_model": best_name,
        "train_matches": int(len(set(g_train.tolist()))),
        "test_matches": int(len(set(groups[test_idx].tolist()))),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "match_overlap_check": overlap,
        "comparison": comparison,
    }
    metadata = {
        "best_model": best_name,
        "teams": team_codes,
        "feature_columns": list(WP_FEATURE_COLUMNS),
        "test_metrics": comparison[best_name]["test"],
    }

    if save_artifacts:
        joblib.dump(best_model, WIN_PROB_MODEL_PATH)
        WIN_PROB_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        WIN_PROB_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        IPL_WIN_PROB_REPLAYS_PATH.write_text(json.dumps(replays, indent=2), encoding="utf-8")

        # Calibration / comparison figure
        names = list(comparison.keys())
        aucs = [comparison[n]["test"]["roc_auc"] for n in names]
        briers = [comparison[n]["test"]["brier"] for n in names]
        x = np.arange(len(names))
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
        b1 = axes[0].bar(x, aucs, color=COLOR_PALETTE[0], width=0.5)
        axes[0].bar_label(b1, fmt="%.3f", padding=3)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(names)
        axes[0].set_ylim(0.5, 1.0)
        axes[0].set_title("2nd-Innings Win Prob — Test ROC-AUC")
        axes[0].grid(axis="y", alpha=0.3)

        b2 = axes[1].bar(x, briers, color=COLOR_PALETTE[3], width=0.5)
        axes[1].bar_label(b2, fmt="%.3f", padding=3)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(names)
        axes[1].set_title("Brier Score (Lower Is Better)")
        axes[1].grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "win_prob_benchmark.png", dpi=150)
        plt.close(fig)

    return metrics


def load_win_prob_model() -> tuple[Pipeline, dict[str, Any]]:
    """Load persisted 2nd-innings win-probability classifier and metadata."""
    if not WIN_PROB_MODEL_PATH.exists() or not WIN_PROB_METADATA_PATH.exists():
        raise FileNotFoundError(
            "Win-probability artifacts not found. Run `cricket-analytics win-prob` first."
        )
    return joblib.load(WIN_PROB_MODEL_PATH), json.loads(
        WIN_PROB_METADATA_PATH.read_text(encoding="utf-8")
    )


def predict_win_probability(
    batting_team: str,
    bowling_team: str,
    target: int,
    current_score: int,
    wickets_lost: int,
    balls_bowled: int,
    *,
    model: Pipeline | None = None,
    metadata: dict[str, Any] | None = None,
) -> WinProbResult:
    """Predict chasing team's win probability with crisp domain boundary handling."""
    if batting_team == bowling_team:
        raise ValueError("batting_team and bowling_team must be different.")
    if target < 1:
        raise ValueError("target must be at least 1.")
    if current_score < 0:
        raise ValueError("current_score cannot be negative.")
    if not 0 <= wickets_lost <= 10:
        raise ValueError("wickets_lost must be in [0, 10].")
    if not 0 <= balls_bowled <= MAX_T20_BALLS:
        raise ValueError(f"balls_bowled must be in [0, {MAX_T20_BALLS}].")

    runs_needed = max(0, target - current_score)
    balls_remaining = MAX_T20_BALLS - balls_bowled
    wickets_in_hand = 10 - wickets_lost
    crr = (current_score * 6.0 / balls_bowled) if balls_bowled > 0 else 0.0
    rrr = (
        (runs_needed * 6.0 / balls_remaining)
        if balls_remaining > 0
        else (0.0 if runs_needed == 0 else 36.0)
    )

    # Terminal chase states
    if runs_needed == 0:
        win_prob = 1.0
    elif wickets_in_hand == 0 or balls_remaining == 0:
        win_prob = 0.0
    else:
        if model is None or metadata is None:
            model, metadata = load_win_prob_model()
        row = pd.DataFrame(
            [
                {
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "runs_needed": runs_needed,
                    "balls_remaining": balls_remaining,
                    "wickets_in_hand": wickets_in_hand,
                    "current_run_rate": crr,
                    "required_run_rate": rrr,
                    "rrr_crr_diff": rrr - crr,
                    "target": target,
                }
            ]
        )
        win_prob = float(model.predict_proba(row)[0, 1])

    return WinProbResult(
        batting_team=batting_team,
        bowling_team=bowling_team,
        target=target,
        current_score=current_score,
        runs_needed=runs_needed,
        balls_remaining=balls_remaining,
        wickets_in_hand=wickets_in_hand,
        current_run_rate=round(crr, 2),
        required_run_rate=round(rrr, 2),
        batting_win_prob=round(win_prob * 100.0, 1),
        bowling_win_prob=round((1.0 - win_prob) * 100.0, 1),
    )
