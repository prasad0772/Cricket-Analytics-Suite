"""Leakage-free T20I first-innings score prediction with SHAP, quantiles, Optuna & replay."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cricket_analytics.config import (
    COLOR_PALETTE,
    DWF_PATH,
    FEATURE_AUDIT_PATH,
    FIGURES_DIR,
    MAX_T20_BALLS,
    MIN_PREDICTION_BALLS,
    OPTUNA_TUNING_PATH,
    RANDOM_STATE,
    SCORE_METADATA_PATH,
    SCORE_METRICS_PATH,
    SCORE_MODEL_PATH,
    SCORE_QUANTILE_MODELS_PATH,
    T20I_REPLAYS_PATH,
    T20I_TEAMS,
    ensure_output_dirs,
)

matplotlib.use("Agg")
optuna.logging.set_verbosity(optuna.logging.WARNING)

CATEGORICAL_FEATURES: tuple[str, ...] = ("batting_team", "bowling_team")
NUMERIC_FEATURES: tuple[str, ...] = (
    "balls_bowled",
    "balls_remaining",
    "total_score",
    "wickets_in_hand",
    "current_run_rate",
    "prev_30_runs",
    "prev_30_wickets",
    "prev_30_dot_balls",
    "prev_30_boundaries",
    "bat_team_prior_avg",
    "bowl_team_prior_conceded",
)
FEATURE_COLUMNS: tuple[str, ...] = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN: str = "total"
GROUP_COLUMN: str = "id"

PHASE_LABELS: dict[str, tuple[int, int]] = {
    "early_middle (5-10 ov)": (30, 60),
    "late_middle (10-15 ov)": (60, 90),
    "death (15-20 ov)": (90, 120),
}

FRIENDLY_FEATURE_NAMES: dict[str, str] = {
    "balls_bowled": "Overs Bowled",
    "balls_remaining": "Overs Remaining",
    "total_score": "Current Score",
    "wickets_in_hand": "Wickets in Hand",
    "current_run_rate": "Current Run Rate",
    "prev_30_runs": "Runs in Last 5 ov",
    "prev_30_wickets": "Wickets Lost (Last 5 ov)",
    "prev_30_dot_balls": "Dot Balls (Last 5 ov)",
    "prev_30_boundaries": "Boundaries (Last 5 ov)",
    "bat_team_prior_avg": "Batting Team Strength",
    "bowl_team_prior_conceded": "Bowling Team Conceded Avg",
}


@dataclass(frozen=True)
class ScorePredictionResult:
    """Structured output returned by :func:`predict_score`."""

    batting_team: str
    bowling_team: str
    overs: float
    balls_bowled: int
    current_score: int
    wickets_lost: int
    predicted_score: int
    interval_low: int
    interval_high: int
    interval_label: str
    phase: str
    projected_crr: float


def _phase_for_balls(balls_bowled: int) -> str:
    if balls_bowled < 60:
        return "early_middle (5-10 ov)"
    if balls_bowled < 90:
        return "late_middle (10-15 ov)"
    return "death (15-20 ov)"


def parse_overs_to_balls(overs: float) -> int:
    """Convert cricket ``over.ball`` notation (e.g. ``10.3``) into integer balls bowled."""
    if not math.isfinite(overs) or overs < 0:
        raise ValueError(f"overs must be a non-negative finite number, got {overs!r}.")
    completed_overs = int(math.floor(overs + 1e-9))
    balls_in_over = round((overs - completed_overs) * 10)
    if completed_overs > 19 or (completed_overs == 20 and balls_in_over > 0):
        raise ValueError(f"overs must be within [0.0, 19.5] for a T20 innings, got {overs!r}.")
    if balls_in_over < 0 or balls_in_over > 5:
        raise ValueError(
            f"Invalid ball digit in cricket overs notation {overs!r}; expected .0 through .5."
        )
    return completed_overs * 6 + balls_in_over


def _add_prior_team_strengths(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute strictly leakage-free expanding prior match averages per team (sorted by match id)."""
    matches = (
        df.groupby(GROUP_COLUMN, as_index=False)
        .agg(
            batting_team=("batting_team", "first"),
            bowling_team=("bowling_team", "first"),
            total=(TARGET_COLUMN, "first"),
        )
        .sort_values(GROUP_COLUMN)
        .reset_index(drop=True)
    )

    global_mean = float(matches["total"].mean())
    bat_history: dict[str, list[float]] = {}
    bowl_history: dict[str, list[float]] = {}
    prior_bat_vals: list[float] = []
    prior_bowl_vals: list[float] = []

    for _, row in matches.iterrows():
        b_tm = str(row["batting_team"])
        w_tm = str(row["bowling_team"])
        # Bayesian smoothing toward global average with pseudo-count=5
        b_hist = bat_history.get(b_tm, [])
        w_hist = bowl_history.get(w_tm, [])
        prior_bat_vals.append((sum(b_hist[-15:]) + 5.0 * global_mean) / (len(b_hist[-15:]) + 5.0))
        prior_bowl_vals.append((sum(w_hist[-15:]) + 5.0 * global_mean) / (len(w_hist[-15:]) + 5.0))

        # Update ONLY after recording the prior (strict causality, zero leakage)
        bat_history.setdefault(b_tm, []).append(float(row["total"]))
        bowl_history.setdefault(w_tm, []).append(float(row["total"]))

    matches["bat_team_prior_avg"] = np.round(prior_bat_vals, 2)
    matches["bowl_team_prior_conceded"] = np.round(prior_bowl_vals, 2)

    out = df.merge(
        matches[[GROUP_COLUMN, "bat_team_prior_avg", "bowl_team_prior_conceded"]],
        on=GROUP_COLUMN,
        how="left",
    )

    # Latest ratings used for live inference
    latest_bat = {
        tm: round((sum(vals[-15:]) + 5.0 * global_mean) / (len(vals[-15:]) + 5.0), 2)
        for tm, vals in bat_history.items()
    }
    latest_bowl = {
        tm: round((sum(vals[-15:]) + 5.0 * global_mean) / (len(vals[-15:]) + 5.0), 2)
        for tm, vals in bowl_history.items()
    }
    strengths = {
        "global_mean": round(global_mean, 2),
        "batting_strength": latest_bat,
        "bowling_conceded": latest_bowl,
    }
    return out, strengths


def load_and_clean_t20i_data(
    path: Path = DWF_PATH,
    min_balls: int = MIN_PREDICTION_BALLS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, audit, filter, and engineer features for 1st-innings T20I score prediction."""
    raw = pd.read_csv(path)
    audit: dict[str, Any] = {
        "raw_rows": int(len(raw)),
        "raw_matches": int(raw[GROUP_COLUMN].nunique()),
        "raw_innings_counts": {str(k): int(v) for k, v in raw["innings"].value_counts().items()},
        "raw_corrupt_over_rows": int(((raw["over"] < 0) | (raw["over"] > 19)).sum()),
        "raw_corrupt_over_values": sorted(
            int(v) for v in raw.loc[(raw["over"] < 0) | (raw["over"] > 19), "over"].unique()
        ),
        "raw_ball_gt_6_rows": int((raw["ball"] > 6).sum()),
    }

    df = raw.copy()
    df = df[df["innings"] == 1]
    audit["after_first_innings_rows"] = int(len(df))

    df = df[(df["over"] >= 0) & (df["over"] <= 19) & (df["ball"] >= 1)]
    audit["after_valid_over_rows"] = int(len(df))

    df = df[df["batting_team"].isin(T20I_TEAMS) & df["bowling_team"].isin(T20I_TEAMS)]

    match_stats = df.groupby(GROUP_COLUMN).agg(
        max_over=("over", "max"),
        max_wickets=("total_wickets", "max"),
    )
    complete_ids = match_stats[
        (match_stats["max_over"] >= 17) | (match_stats["max_wickets"] >= 9)
    ].index
    audit["dropped_incomplete_matches"] = int(df[GROUP_COLUMN].nunique() - len(complete_ids))
    df = df[df[GROUP_COLUMN].isin(complete_ids)].copy()

    # Add causal prior-match team strength features before dropping < 5 ov rows
    df, team_strengths = _add_prior_team_strengths(df)
    audit["team_strength_global_mean"] = team_strengths["global_mean"]

    legal_ball_in_over = df["ball"].clip(upper=6)
    df["balls_bowled"] = (df["over"] * 6 + legal_ball_in_over).clip(upper=MAX_T20_BALLS)
    df["balls_remaining"] = MAX_T20_BALLS - df["balls_bowled"]
    df["wickets_in_hand"] = (10 - df["total_wickets"]).clip(lower=0, upper=10)
    df["current_run_rate"] = np.where(
        df["balls_bowled"] > 0,
        df["total_score"] * 6.0 / df["balls_bowled"],
        0.0,
    )

    df = df[df["balls_bowled"] >= min_balls].copy().reset_index(drop=True)
    audit["clean_rows"] = int(len(df))
    audit["clean_matches"] = int(df[GROUP_COLUMN].nunique())
    audit["clean_target_min"] = int(df[TARGET_COLUMN].min())
    audit["clean_target_max"] = int(df[TARGET_COLUMN].max())
    audit["clean_target_mean"] = round(float(df[TARGET_COLUMN].mean()), 2)
    audit["min_balls_filter"] = min_balls
    df.attrs["team_strengths"] = team_strengths
    return df, audit


def _make_preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    numeric_transformer: Any = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    categories=[list(T20I_TEAMS), list(T20I_TEAMS)],
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                list(CATEGORICAL_FEATURES),
            ),
            ("num", numeric_transformer, list(NUMERIC_FEATURES)),
        ]
    )


def _tune_ridge_with_optuna(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    g_train: np.ndarray,
    n_trials: int = 12,
) -> tuple[float, list[dict[str, float]]]:
    gkf = GroupKFold(n_splits=5)
    history: list[dict[str, float]] = []

    def objective(trial: optuna.Trial) -> float:
        alpha = trial.suggest_float("alpha", 0.5, 500.0, log=True)
        pipe = Pipeline(
            [
                ("preprocess", _make_preprocessor(scale_numeric=True)),
                ("model", Ridge(alpha=alpha)),
            ]
        )
        cv = cross_validate(
            pipe,
            x_train,
            y_train,
            groups=g_train,
            cv=gkf,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        mae = float(-cv["test_score"].mean())
        history.append(
            {"trial": int(trial.number), "alpha": round(alpha, 3), "cv_mae": round(mae, 4)}
        )
        return mae

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return float(study.best_params["alpha"]), history


def build_candidate_models(
    random_state: int = RANDOM_STATE,
    ridge_alpha: float = 10.0,
) -> dict[str, Pipeline]:
    """Build scikit-learn candidate regression pipelines for comparison."""
    return {
        "LinearRegression": Pipeline(
            [
                ("preprocess", _make_preprocessor(scale_numeric=False)),
                ("model", LinearRegression()),
            ]
        ),
        "Ridge": Pipeline(
            [
                ("preprocess", _make_preprocessor(scale_numeric=True)),
                ("model", Ridge(alpha=ridge_alpha)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("preprocess", _make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=120,
                        max_depth=12,
                        min_samples_leaf=20,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("preprocess", _make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=200,
                        learning_rate=0.05,
                        max_depth=6,
                        min_samples_leaf=50,
                        l2_regularization=1.0,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _train_quantile_models(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    random_state: int = RANDOM_STATE,
) -> dict[str, Pipeline]:
    """Train dynamic q10 and q90 quantile regressors for context-aware prediction bands."""
    quantiles: dict[str, Pipeline] = {}
    for label, q_val in (("q10", 0.10), ("q90", 0.90)):
        pipe = Pipeline(
            [
                ("preprocess", _make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="quantile",
                        quantile=q_val,
                        max_iter=150,
                        learning_rate=0.06,
                        max_depth=5,
                        min_samples_leaf=60,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        pipe.fit(x_train, y_train)
        quantiles[label] = pipe
    return quantiles


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _compute_phase_metrics(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    balls = test_df["balls_bowled"].to_numpy()
    residuals = y_true - y_pred
    for label, (low, high) in PHASE_LABELS.items():
        mask = (balls >= low) & (balls <= high if high == MAX_T20_BALLS else balls < high)
        if not np.any(mask):
            continue
        metrics = _evaluate_predictions(y_true[mask], y_pred[mask])
        metrics["count"] = int(mask.sum())
        metrics["q10"] = round(float(np.quantile(residuals[mask], 0.10)), 2)
        metrics["q90"] = round(float(np.quantile(residuals[mask], 0.90)), 2)
        results[label] = metrics
    return results


def _build_replay_samples(
    test_df: pd.DataFrame,
    best_model: Pipeline,
    quantile_models: dict[str, Pipeline],
    n_matches: int = 8,
    cqr_margin: float = 0.0,
) -> list[dict[str, Any]]:
    """Build over-by-over replay trajectories on held-out unseen T20I matches."""
    match_ids = sorted(test_df[GROUP_COLUMN].unique().tolist())
    # Pick diverse spread across the test set (including high & low scoring matches)
    ranked = test_df.groupby(GROUP_COLUMN)[TARGET_COLUMN].first().sort_values().index.tolist()
    if len(ranked) > n_matches:
        idxs = np.linspace(0, len(ranked) - 1, n_matches, dtype=int)
        chosen_ids = [ranked[i] for i in idxs]
    else:
        chosen_ids = match_ids

    samples: list[dict[str, Any]] = []
    for mid in chosen_ids:
        sub = test_df[test_df[GROUP_COLUMN] == mid].sort_values("balls_bowled")
        sub_ov = sub.groupby("over", as_index=False).last().sort_values("over")
        if len(sub_ov) < 6:
            continue
        x_ov = sub_ov[list(FEATURE_COLUMNS)]
        preds = np.maximum(best_model.predict(x_ov), sub_ov["total_score"].to_numpy())
        q10 = np.maximum(
            quantile_models["q10"].predict(x_ov) - cqr_margin, sub_ov["total_score"].to_numpy()
        )
        q90 = np.maximum(quantile_models["q90"].predict(x_ov) + cqr_margin, preds)
        bat_tm = str(sub_ov["batting_team"].iloc[0])
        bowl_tm = str(sub_ov["bowling_team"].iloc[0])
        actual_total = int(sub_ov[TARGET_COLUMN].iloc[0])
        samples.append(
            {
                "match_id": int(mid),
                "label": f"{bat_tm} vs {bowl_tm} (Final: {actual_total})",
                "batting_team": bat_tm,
                "bowling_team": bowl_tm,
                "actual_total": actual_total,
                "points": [
                    {
                        "over": int(row["over"]) + 1,
                        "current_score": int(row["total_score"]),
                        "wickets": int(row["total_wickets"]),
                        "crr_pace": round(float(row["current_run_rate"]) * 20.0, 1),
                        "predicted": round(float(p), 1),
                        "q10": round(float(lo), 1),
                        "q90": round(float(hi), 1),
                    }
                    for (_, row), p, lo, hi in zip(sub_ov.iterrows(), preds, q10, q90, strict=True)
                ],
            }
        )
    return samples


def _plot_model_comparison(comparison: dict[str, dict[str, Any]], output_path: Path) -> None:
    names = list(comparison.keys())
    maes = [comparison[n]["test"]["mae"] for n in names]
    rmses = [comparison[n]["test"]["rmse"] for n in names]

    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars_mae = ax.bar(x - width / 2, maes, width, label="MAE (runs)", color=COLOR_PALETTE[0])
    bars_rmse = ax.bar(x + width / 2, rmses, width, label="RMSE (runs)", color=COLOR_PALETTE[3])

    ax.bar_label(bars_mae, fmt="%.1f", padding=3, fontsize=9)
    ax.bar_label(bars_rmse, fmt="%.1f", padding=3, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Error (Runs)")
    ax.set_title("T20I 1st-Innings Score Prediction — Match-Grouped Test Performance")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_residuals_and_phases(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    best_name: str,
    output_path: Path,
) -> None:
    residuals = y_true - y_pred
    balls = test_df["balls_bowled"].to_numpy()
    over_bins = np.clip((balls // 6).astype(int), 5, 20)
    mae_by_over = (
        pd.DataFrame({"over": over_bins, "abs_err": np.abs(residuals)})
        .groupby("over")["abs_err"]
        .mean()
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].scatter(y_pred, y_true, alpha=0.12, s=10, color=COLOR_PALETTE[0])
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, "--", color=COLOR_PALETTE[3], linewidth=1.5, label="Ideal y = x")
    axes[0].set_title(f"Actual vs. Predicted ({best_name})")
    axes[0].set_xlabel("Predicted Final Score")
    axes[0].set_ylabel("Actual Final Score")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].hist(residuals, bins=40, color=COLOR_PALETTE[1], edgecolor="white", alpha=0.9)
    axes[1].axvline(0, color=COLOR_PALETTE[3], linestyle="--", linewidth=1.5)
    axes[1].set_title("Residual Distribution (Actual - Predicted)")
    axes[1].set_xlabel("Residual (Runs)")
    axes[1].set_ylabel("Deliveries")
    axes[1].grid(alpha=0.3)

    axes[2].plot(mae_by_over.index, mae_by_over.values, marker="o", color=COLOR_PALETTE[2])
    axes[2].set_title("MAE by Innings Stage (Test Matches)")
    axes[2].set_xlabel("Completed Overs")
    axes[2].set_ylabel("Mean Absolute Error (Runs)")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    data_path: Path = DWF_PATH,
    save_artifacts: bool = True,
    optuna_trials: int = 12,
) -> dict[str, Any]:
    """Train leakage-free score models, Optuna-tuned Ridge, quantile bands, SHAP background & replays."""
    ensure_output_dirs()
    df, audit = load_and_clean_t20i_data(data_path)
    team_strengths = df.attrs.get("team_strengths", {"global_mean": 162.0})

    x_all = df[list(FEATURE_COLUMNS)]
    y_all = df[TARGET_COLUMN].to_numpy(dtype=float)
    groups = df[GROUP_COLUMN].to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(x_all, y_all, groups=groups))

    train_matches = set(groups[train_idx].tolist())
    test_matches = set(groups[test_idx].tolist())
    overlap_matches = len(train_matches & test_matches)

    x_train, x_test = x_all.iloc[train_idx], x_all.iloc[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    g_train = groups[train_idx]
    test_df = df.iloc[test_idx].copy()

    # Optuna hyperparameter tuning for Ridge
    best_alpha, optuna_history = _tune_ridge_with_optuna(
        x_train, y_train, g_train, n_trials=optuna_trials
    )

    crr_pred = np.clip(
        test_df["current_run_rate"].to_numpy() * 20.0,
        test_df["total_score"].to_numpy(),
        300.0,
    )
    comparison: dict[str, dict[str, Any]] = {
        "Baseline (CRR x 20)": {
            "test": _evaluate_predictions(y_test, crr_pred),
            "cv_mae_mean": None,
            "cv_mae_std": None,
            "cv_r2_mean": None,
        }
    }

    gkf = GroupKFold(n_splits=5)
    candidates = build_candidate_models(RANDOM_STATE, ridge_alpha=best_alpha)
    fitted_models: dict[str, Pipeline] = {}
    test_preds: dict[str, np.ndarray] = {}

    for name, pipeline in candidates.items():
        cv = cross_validate(
            pipeline,
            x_train,
            y_train,
            groups=g_train,
            cv=gkf,
            scoring=("neg_mean_absolute_error", "r2"),
            n_jobs=-1,
        )
        pipeline.fit(x_train, y_train)
        preds = np.maximum(pipeline.predict(x_test), test_df["total_score"].to_numpy())
        fitted_models[name] = pipeline
        test_preds[name] = preds
        comparison[name] = {
            "test": _evaluate_predictions(y_test, preds),
            "cv_mae_mean": round(float(-cv["test_neg_mean_absolute_error"].mean()), 3),
            "cv_mae_std": round(float(cv["test_neg_mean_absolute_error"].std()), 3),
            "cv_r2_mean": round(float(cv["test_r2"].mean()), 4),
        }

    best_name = min(candidates.keys(), key=lambda n: comparison[n]["cv_mae_mean"])
    best_pipeline = fitted_models[best_name]
    best_preds = test_preds[best_name]
    phase_metrics = _compute_phase_metrics(test_df, y_test, best_preds)

    # Train dynamic quantile models with split-conformal calibration (CQR) on match groups
    cal_gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
    fit_sub_idx, cal_sub_idx = next(cal_gss.split(x_train, y_train, groups=g_train))
    cal_quantiles = _train_quantile_models(
        x_train.iloc[fit_sub_idx], y_train[fit_sub_idx], random_state=RANDOM_STATE
    )
    cal_lo = cal_quantiles["q10"].predict(x_train.iloc[cal_sub_idx])
    cal_hi = cal_quantiles["q90"].predict(x_train.iloc[cal_sub_idx])
    y_cal = y_train[cal_sub_idx]
    nonconf = np.maximum(cal_lo - y_cal, y_cal - cal_hi)
    n_cal = len(nonconf)
    q_level = min(1.0, math.ceil((n_cal + 1) * 0.80) / n_cal)
    cqr_margin = round(float(np.quantile(np.maximum(nonconf, 0.0), q_level)), 2)

    quantile_models = _train_quantile_models(x_train, y_train, random_state=RANDOM_STATE)
    q10_test = np.maximum(
        quantile_models["q10"].predict(x_test) - cqr_margin, test_df["total_score"].to_numpy()
    )
    q90_test = np.maximum(quantile_models["q90"].predict(x_test) + cqr_margin, best_preds)
    coverage_80 = round(float(np.mean((y_test >= q10_test) & (y_test <= q90_test))), 4)

    # Precompute compact SHAP background mean vector for linear explainer speed
    bg_sample = x_train.sample(n=min(300, len(x_train)), random_state=RANDOM_STATE)
    bg_transformed = best_pipeline.named_steps["preprocess"].transform(bg_sample)
    bg_feature_names = list(best_pipeline.named_steps["preprocess"].get_feature_names_out())

    # Legacy leaky row-level split reference
    rng_train_idx, rng_test_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.25,
        random_state=RANDOM_STATE,
    )
    leaky_lr = Pipeline(
        [
            ("preprocess", _make_preprocessor(scale_numeric=False)),
            ("model", LinearRegression()),
        ]
    )
    leaky_lr.fit(x_all.iloc[rng_train_idx], y_all[rng_train_idx])
    leaky_mae = round(
        float(mean_absolute_error(y_all[rng_test_idx], leaky_lr.predict(x_all.iloc[rng_test_idx]))),
        3,
    )

    replays = _build_replay_samples(
        test_df, best_pipeline, quantile_models, n_matches=8, cqr_margin=cqr_margin
    )

    metrics_payload: dict[str, Any] = {
        "best_model": best_name,
        "best_ridge_alpha": round(best_alpha, 3),
        "split_strategy": "GroupShuffleSplit(test_size=0.20, group=match_id) + 5-fold GroupKFold CV",
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_matches": len(train_matches),
        "test_matches": len(test_matches),
        "match_overlap_check": overlap_matches,
        "cqr_margin": cqr_margin,
        "quantile_80_coverage": coverage_80,
        "comparison": comparison,
        "best_model_phase_metrics": phase_metrics,
        "leaky_row_split_lr_mae_reference": leaky_mae,
    }

    metadata_payload: dict[str, Any] = {
        "best_model": best_name,
        "best_ridge_alpha": round(best_alpha, 3),
        "feature_columns": list(FEATURE_COLUMNS),
        "teams": list(T20I_TEAMS),
        "min_balls": MIN_PREDICTION_BALLS,
        "max_balls": MAX_T20_BALLS,
        "cqr_margin": cqr_margin,
        "quantile_80_coverage": coverage_80,
        "phase_intervals": {
            phase: {"q10": vals["q10"], "q90": vals["q90"]} for phase, vals in phase_metrics.items()
        },
        "team_strengths": team_strengths,
        "shap_feature_names": bg_feature_names,
        "shap_background_mean": [round(float(v), 6) for v in bg_transformed.mean(axis=0)],
        "test_metrics": comparison[best_name]["test"],
        "cv_mae_mean": comparison[best_name]["cv_mae_mean"],
    }

    tuning_payload: dict[str, Any] = {
        "optimizer": "Optuna TPE",
        "model": "Ridge",
        "metric": "5-Fold GroupKFold CV MAE",
        "best_alpha": round(best_alpha, 3),
        "best_cv_mae": round(min(h["cv_mae"] for h in optuna_history), 4),
        "trials": optuna_history,
    }

    if save_artifacts:
        joblib.dump(best_pipeline, SCORE_MODEL_PATH)
        joblib.dump(quantile_models, SCORE_QUANTILE_MODELS_PATH)
        SCORE_METADATA_PATH.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
        SCORE_METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
        FEATURE_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        OPTUNA_TUNING_PATH.write_text(json.dumps(tuning_payload, indent=2), encoding="utf-8")
        T20I_REPLAYS_PATH.write_text(json.dumps(replays, indent=2), encoding="utf-8")
        _plot_model_comparison(comparison, FIGURES_DIR / "score_model_comparison.png")
        _plot_residuals_and_phases(
            test_df,
            y_test,
            best_preds,
            best_name,
            FIGURES_DIR / "score_residuals_and_phases.png",
        )

    return metrics_payload


def load_score_model() -> tuple[Pipeline, dict[str, Any]]:
    """Load the persisted scikit-learn pipeline and its metadata."""
    if not SCORE_MODEL_PATH.exists() or not SCORE_METADATA_PATH.exists():
        raise FileNotFoundError(
            "Trained score prediction artifacts not found. Run `cricket-analytics train` first."
        )
    pipeline = joblib.load(SCORE_MODEL_PATH)
    metadata = json.loads(SCORE_METADATA_PATH.read_text(encoding="utf-8"))
    return pipeline, metadata


def load_quantile_models() -> dict[str, Pipeline] | None:
    """Load trained dynamic q10/q90 quantile pipelines if available."""
    if SCORE_QUANTILE_MODELS_PATH.exists():
        return joblib.load(SCORE_QUANTILE_MODELS_PATH)
    return None


def _build_feature_row(
    batting_team: str,
    bowling_team: str,
    overs: float,
    current_score: int,
    wickets_lost: int,
    prev_30_runs: int,
    prev_30_wickets: int,
    prev_30_dot_balls: int,
    prev_30_boundaries: int,
    metadata: dict[str, Any],
) -> tuple[pd.DataFrame, int, float]:
    if batting_team not in T20I_TEAMS:
        raise ValueError(f"Unknown batting_team {batting_team!r}. Choose from {T20I_TEAMS}.")
    if bowling_team not in T20I_TEAMS:
        raise ValueError(f"Unknown bowling_team {bowling_team!r}. Choose from {T20I_TEAMS}.")
    if batting_team == bowling_team:
        raise ValueError("batting_team and bowling_team must be different.")

    balls_bowled = parse_overs_to_balls(overs)
    if balls_bowled < MIN_PREDICTION_BALLS:
        raise ValueError(
            f"overs must be at least 5.0 (30 balls) for the 30-ball rolling model, got {overs!r}."
        )
    if current_score < 0:
        raise ValueError(f"current_score cannot be negative, got {current_score}.")
    if not 0 <= wickets_lost <= 10:
        raise ValueError(f"wickets_lost must be in [0, 10], got {wickets_lost}.")
    if prev_30_runs < 0 or prev_30_runs > current_score:
        raise ValueError(
            f"prev_30_runs ({prev_30_runs}) must be between 0 and current_score ({current_score})."
        )
    if prev_30_wickets < 0 or prev_30_wickets > wickets_lost:
        raise ValueError(
            f"prev_30_wickets ({prev_30_wickets}) must be between 0 and wickets_lost ({wickets_lost})."
        )
    if prev_30_dot_balls < 0 or prev_30_boundaries < 0:
        raise ValueError("prev_30_dot_balls and prev_30_boundaries must be non-negative.")
    if prev_30_dot_balls + prev_30_boundaries > 30:
        raise ValueError(
            "prev_30_dot_balls + prev_30_boundaries cannot exceed 30 balls in a 30-ball window."
        )

    strengths = metadata.get("team_strengths", {})
    global_mean = float(strengths.get("global_mean", 162.0))
    bat_prior = float(strengths.get("batting_strength", {}).get(batting_team, global_mean))
    bowl_prior = float(strengths.get("bowling_conceded", {}).get(bowling_team, global_mean))

    balls_remaining = MAX_T20_BALLS - balls_bowled
    wickets_in_hand = 10 - wickets_lost
    current_run_rate = current_score * 6.0 / balls_bowled

    row = pd.DataFrame(
        [
            {
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "balls_bowled": balls_bowled,
                "balls_remaining": balls_remaining,
                "total_score": current_score,
                "wickets_in_hand": wickets_in_hand,
                "current_run_rate": current_run_rate,
                "prev_30_runs": prev_30_runs,
                "prev_30_wickets": prev_30_wickets,
                "prev_30_dot_balls": prev_30_dot_balls,
                "prev_30_boundaries": prev_30_boundaries,
                "bat_team_prior_avg": bat_prior,
                "bowl_team_prior_conceded": bowl_prior,
            }
        ]
    )
    return row, balls_bowled, current_run_rate


def _friendly_shap_label(raw_name: str) -> str:
    clean = raw_name.replace("num__", "").replace("cat__", "")
    if clean in FRIENDLY_FEATURE_NAMES:
        return FRIENDLY_FEATURE_NAMES[clean]
    if clean.startswith("batting_team_"):
        return f"{clean.replace('batting_team_', '')} Batting"
    if clean.startswith("bowling_team_"):
        return f"{clean.replace('bowling_team_', '')} Bowling"
    return clean


def explain_score_prediction(
    row: pd.DataFrame,
    model: Pipeline,
    metadata: dict[str, Any],
    top_n: int = 8,
) -> dict[str, Any]:
    """Compute exact SHAP feature contributions explaining a single score prediction."""
    pre = model.named_steps["preprocess"]
    est = model.named_steps["model"]
    x_trans = pre.transform(row)
    raw_names = metadata.get("shap_feature_names") or list(pre.get_feature_names_out())

    if hasattr(est, "coef_"):
        bg_mean = np.array(
            metadata.get("shap_background_mean", np.zeros(x_trans.shape[1])),
            dtype=float,
        ).reshape(1, -1)
        explainer = shap.LinearExplainer(est, bg_mean)
        shap_vals = np.asarray(explainer.shap_values(x_trans))[0]
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    else:
        explainer = shap.TreeExplainer(est)
        shap_vals = np.asarray(explainer.shap_values(x_trans))[0]
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    items = [
        {"feature": _friendly_shap_label(name), "impact": round(float(val), 2)}
        for name, val in zip(raw_names, shap_vals, strict=True)
        if abs(float(val)) >= 0.05
    ]
    items.sort(key=lambda d: abs(d["impact"]), reverse=True)
    return {
        "base_value": round(base_val, 1),
        "contributions": items[:top_n],
    }


def predict_score(
    batting_team: str,
    bowling_team: str,
    overs: float,
    current_score: int,
    wickets_lost: int,
    prev_30_runs: int,
    prev_30_wickets: int,
    prev_30_dot_balls: int,
    prev_30_boundaries: int,
    *,
    model: Pipeline | None = None,
    metadata: dict[str, Any] | None = None,
    quantile_models: dict[str, Pipeline] | None = None,
) -> ScorePredictionResult:
    """Validate match state inputs and predict final 1st-innings T20I score + dynamic range."""
    if model is None or metadata is None:
        model, metadata = load_score_model()
    if quantile_models is None:
        quantile_models = load_quantile_models()

    row, balls_bowled, current_run_rate = _build_feature_row(
        batting_team,
        bowling_team,
        overs,
        current_score,
        wickets_lost,
        prev_30_runs,
        prev_30_wickets,
        prev_30_dot_balls,
        prev_30_boundaries,
        metadata,
    )

    raw_pred = float(model.predict(row)[0])
    predicted = max(current_score, round(raw_pred))
    phase = _phase_for_balls(balls_bowled)

    if quantile_models is not None and "q10" in quantile_models and "q90" in quantile_models:
        cqr_margin = float(metadata.get("cqr_margin", 0.0))
        q10_val = float(quantile_models["q10"].predict(row)[0]) - cqr_margin
        q90_val = float(quantile_models["q90"].predict(row)[0]) + cqr_margin
        interval_low = max(current_score, min(predicted, round(q10_val)))
        interval_high = max(predicted, round(q90_val))
        interval_label = "Conformalized 80% quantile interval (CQR q10–q90)"
    else:
        intervals = metadata.get("phase_intervals", {}).get(phase, {"q10": -18.0, "q90": 18.0})
        interval_low = max(current_score, round(raw_pred + float(intervals["q10"])))
        interval_high = max(predicted, round(raw_pred + float(intervals["q90"])))
        interval_label = "Empirical 80% phase interval (q10-q90 residuals)"

    return ScorePredictionResult(
        batting_team=batting_team,
        bowling_team=bowling_team,
        overs=overs,
        balls_bowled=balls_bowled,
        current_score=current_score,
        wickets_lost=wickets_lost,
        predicted_score=predicted,
        interval_low=interval_low,
        interval_high=interval_high,
        interval_label=interval_label,
        phase=phase,
        projected_crr=round(current_run_rate * 20.0, 1),
    )


def predict_score_with_explanation(
    batting_team: str,
    bowling_team: str,
    overs: float,
    current_score: int,
    wickets_lost: int,
    prev_30_runs: int,
    prev_30_wickets: int,
    prev_30_dot_balls: int,
    prev_30_boundaries: int,
    *,
    model: Pipeline | None = None,
    metadata: dict[str, Any] | None = None,
    quantile_models: dict[str, Pipeline] | None = None,
) -> tuple[ScorePredictionResult, dict[str, Any]]:
    """Return both the validated score prediction and its SHAP contribution breakdown."""
    if model is None or metadata is None:
        model, metadata = load_score_model()
    result = predict_score(
        batting_team,
        bowling_team,
        overs,
        current_score,
        wickets_lost,
        prev_30_runs,
        prev_30_wickets,
        prev_30_dot_balls,
        prev_30_boundaries,
        model=model,
        metadata=metadata,
        quantile_models=quantile_models,
    )
    row, _, _ = _build_feature_row(
        batting_team,
        bowling_team,
        overs,
        current_score,
        wickets_lost,
        prev_30_runs,
        prev_30_wickets,
        prev_30_dot_balls,
        prev_30_boundaries,
        metadata,
    )
    explanation = explain_score_prediction(row, model, metadata)
    return result, explanation
