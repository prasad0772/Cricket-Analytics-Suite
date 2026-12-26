"""Central configuration, filesystem paths, and cricket domain constants."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
ASSETS_DIR: Path = REPORTS_DIR / "assets"

# Raw datasets
DWF_PATH: Path = RAW_DATA_DIR / "Data_with_features.csv"
IPL_BALL_BY_BALL_PATH: Path = RAW_DATA_DIR / "Ball_by_Ball.csv"
IPL_MATCH_PATH: Path = RAW_DATA_DIR / "Match.csv"
IPL_PLAYER_PATH: Path = RAW_DATA_DIR / "Player.csv"
IPL_PLAYER_MATCH_PATH: Path = RAW_DATA_DIR / "Player_Match.csv"
IPL_TEAM_PATH: Path = RAW_DATA_DIR / "Team.csv"
IPL_SEASON_PATH: Path = RAW_DATA_DIR / "Season.csv"
ODI_CRICKET_PATH: Path = RAW_DATA_DIR / "Cricket.csv"

# Score prediction artifacts
SCORE_MODEL_PATH: Path = MODELS_DIR / "score_predictor.joblib"
SCORE_QUANTILE_MODELS_PATH: Path = MODELS_DIR / "score_quantile_models.joblib"
SCORE_METADATA_PATH: Path = MODELS_DIR / "score_predictor_metadata.json"
SCORE_METRICS_PATH: Path = PROCESSED_DATA_DIR / "score_prediction_metrics.json"
FEATURE_AUDIT_PATH: Path = PROCESSED_DATA_DIR / "feature_audit.json"
OPTUNA_TUNING_PATH: Path = PROCESSED_DATA_DIR / "optuna_tuning.json"
T20I_REPLAYS_PATH: Path = PROCESSED_DATA_DIR / "t20i_replay_samples.json"

# Win probability artifacts
WIN_PROB_MODEL_PATH: Path = MODELS_DIR / "win_prob_model.joblib"
WIN_PROB_METADATA_PATH: Path = MODELS_DIR / "win_prob_metadata.json"
WIN_PROB_METRICS_PATH: Path = PROCESSED_DATA_DIR / "win_prob_metrics.json"
IPL_WIN_PROB_REPLAYS_PATH: Path = PROCESSED_DATA_DIR / "ipl_win_prob_replays.json"

# IPL clustering & advanced insight artifacts
BATSMEN_CLUSTERS_PATH: Path = PROCESSED_DATA_DIR / "batsmen_clusters.csv"
BOWLERS_CLUSTERS_PATH: Path = PROCESSED_DATA_DIR / "bowlers_clusters.csv"
ALL_ROUNDERS_PATH: Path = PROCESSED_DATA_DIR / "all_rounders.csv"
WELL_ROUNDED_TEAM_PATH: Path = PROCESSED_DATA_DIR / "well_rounded_team.csv"
IPL_CLUSTERING_METRICS_PATH: Path = PROCESSED_DATA_DIR / "ipl_clustering_metrics.json"
IPL_GMM_BATTERS_PATH: Path = PROCESSED_DATA_DIR / "ipl_gmm_batters.csv"
IPL_GMM_BOWLERS_PATH: Path = PROCESSED_DATA_DIR / "ipl_gmm_bowlers.csv"
IPL_PHASE_BATTERS_PATH: Path = PROCESSED_DATA_DIR / "ipl_phase_batters.csv"
IPL_PHASE_BOWLERS_PATH: Path = PROCESSED_DATA_DIR / "ipl_phase_bowlers.csv"
IPL_PARTNERSHIPS_PATH: Path = PROCESSED_DATA_DIR / "ipl_partnerships.csv"
IPL_FIELDING_PATH: Path = PROCESSED_DATA_DIR / "ipl_fielding.csv"
IPL_VENUE_STATS_PATH: Path = PROCESSED_DATA_DIR / "ipl_venue_stats.csv"
IPL_SEASON_TRENDS_PATH: Path = PROCESSED_DATA_DIR / "ipl_season_trends.csv"
IPL_TEAM_H2H_PATH: Path = PROCESSED_DATA_DIR / "ipl_team_h2h.csv"
IPL_DREAM_XI_PATH: Path = PROCESSED_DATA_DIR / "ipl_dream_xi.csv"
IPL_PLAYER_ROLES_PATH: Path = PROCESSED_DATA_DIR / "ipl_player_roles.csv"
IPL_INSIGHTS_SUMMARY_PATH: Path = PROCESSED_DATA_DIR / "ipl_insights_summary.json"

# ODI & validation artifacts
ODI_CLUSTERS_PATH: Path = PROCESSED_DATA_DIR / "odi_batsmen_clusters.csv"
ODI_METRICS_PATH: Path = PROCESSED_DATA_DIR / "odi_clustering_metrics.json"
VALIDATION_REPORT_PATH: Path = PROCESSED_DATA_DIR / "validation_report.json"

# Reproducibility & palette
RANDOM_STATE: int = 42
COLOR_PALETTE: list[str] = ["#023e8a", "#0096c7", "#2a9d8f", "#ff5400", "#ffbd00", "#6c5ce7"]

# Cricket domain constants
T20I_TEAMS: tuple[str, ...] = (
    "Australia",
    "Bangladesh",
    "England",
    "India",
    "New Zealand",
    "Pakistan",
    "South Africa",
    "Sri Lanka",
    "West Indies",
)

BOWLER_DISMISSAL_TYPES: frozenset[str] = frozenset(
    {"caught", "bowled", "lbw", "stumped", "caught and bowled", "hit wicket"}
)

NON_BOWLER_EXTRAS: frozenset[str] = frozenset({"byes", "legbyes", "penalty"})
ILLEGAL_DELIVERY_EXTRAS: frozenset[str] = frozenset({"wides", "noballs"})

# Minimum sample thresholds for reliable T20 player profiling
MIN_BATTER_BALLS: int = 150
MIN_BOWLER_OVERS: int = 20

# Match-phase boundaries (by legal balls bowled in a 20-over T20 innings)
MIN_PREDICTION_BALLS: int = 30
MAX_T20_BALLS: int = 120


def ensure_output_dirs() -> None:
    """Create output directories if they do not already exist."""
    for directory in (PROCESSED_DATA_DIR, MODELS_DIR, FIGURES_DIR, ASSETS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
