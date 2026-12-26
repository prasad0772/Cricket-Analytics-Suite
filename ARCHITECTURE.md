# Architecture — Cricket Analytics Suite (v2.0)

**Author:** K Omkar Prasad

This document describes the architecture, data flow, modeling boundaries, API contracts, security posture, and deployment topology of the **Cricket Analytics Suite**.

---

## 1. System Overview

The system separates **offline training & analytics generation**, **shared domain logic**, and **online serving interfaces** so every entry point (CLI, FastAPI, Streamlit, Jupyter notebooks, and pytest) executes the exact same validated code path.

```mermaid
flowchart LR
    subgraph Raw["Raw Data (data/raw/)"]
        T20I["Data_with_features.csv"]
        IPL["Ball_by_Ball / Match / Player / Player_Match / Season / Team"]
        ODI["Cricket.csv"]
        ZIP["Cricsheet JSON ZIP (Optional)"]
    end

    subgraph Core["Shared Package (src/cricket_analytics/)"]
        ING["cricsheet_ingest.py"]
        VAL["data_validation.py (Pandera)"]
        SP["score_prediction.py (Optuna + Ridge + CQR + SHAP)"]
        WP["win_probability.py (LogReg / HGBC)"]
        PC["player_clustering.py (Compliant Stats + K-Means)"]
        INS["ipl_insights.py (Matchups + Phases + GMM + MILP XI)"]
        ODIM["odi_clustering.py (Hopkins + K-Means + Dendrogram)"]
    end

    subgraph Artifacts["Persisted Artifacts"]
        MOD["models/*.joblib & *_metadata.json"]
        PROC["data/processed/*.csv & *.json"]
        FIGS["reports/figures/*.png"]
    end

    subgraph Serving["User & Service Interfaces"]
        CLI["cli.py (cricket-analytics)"]
        API["api.py (FastAPI + Swagger)"]
        UI["app/streamlit_app.py (6-Tab Dark/Light UI)"]
        NB["notebooks/01–03"]
    end

    ZIP --> ING --> IPL
    T20I --> VAL
    IPL --> VAL
    ODI --> VAL
    T20I --> SP --> MOD
    SP --> PROC
    SP --> FIGS
    IPL --> WP --> MOD
    WP --> PROC
    WP --> FIGS
    IPL --> PC --> PROC
    PC --> FIGS
    PROC --> INS --> PROC
    ODI --> ODIM --> PROC
    ODIM --> FIGS

    MOD --> CLI
    MOD --> API
    MOD --> UI
    PROC --> API
    PROC --> UI
    Core --> NB
```

---

## 2. Package & Directory Layout

| Path | Responsibility |
| :--- | :--- |
| `src/cricket_analytics/config.py` | Central filesystem paths, seeds (`RANDOM_STATE = 42`), cricket rule constants (`BOWLER_DISMISSAL_TYPES`, `NON_BOWLER_EXTRAS`, `ILLEGAL_DELIVERY_EXTRAS`), and output dir helpers. |
| `src/cricket_analytics/data_validation.py` | Pandera schema & anomaly checks across all 8 raw CSVs (`validation_report.json`). |
| `src/cricket_analytics/cricsheet_ingest.py` | Safe offline ZIP parser converting Cricsheet JSON v1.0+ match files into normalized CSV tables with ZIP-slip validation. |
| `src/cricket_analytics/score_prediction.py` | Causal T20I cleaning & team-strength priors, `GroupShuffleSplit` + 5-fold `GroupKFold` CV, Optuna TPE tuning, dynamic CQR quantile intervals, SHAP `LinearExplainer`, and match replay generation. |
| `src/cricket_analytics/win_probability.py` | 2nd-innings IPL chase state construction, match-grouped classification benchmark (`LogisticRegression` vs `HistGradientBoostingClassifier`), terminal state guards, and close-thriller replay generation. |
| `src/cricket_analytics/player_clustering.py` | Vectorized cricket-rule-compliant IPL batting & bowling stats, `StandardScaler` K-Means (`k=4`), archetype centroid labeling, and balanced squad ranking. |
| `src/cricket_analytics/ipl_insights.py` | Phase splits (`Powerplay`/`Middle`/`Death`), batter-vs-bowler head-to-head stats, cosine-similarity scouting, GMM soft role probabilities, `scipy.optimize.milp` Dream XI optimizer, partnerships, fielding leaderboard, venues, seasons, and franchise H2H win matrix. |
| `src/cricket_analytics/odi_clustering.py` | Reproducible Hopkins statistic, silhouette-guided K-Means, and complete-linkage dendrogram (`Ave`, `BF`, `SR`). |
| `src/cricket_analytics/cli.py` | Console script `cricket-analytics` dispatching `validate`, `train`, `win-prob`, `cluster`, `insights`, `odi`, `ingest-cricsheet`, `predict`, and `all`. |
| `src/cricket_analytics/api.py` | FastAPI REST service with Pydantic v2 schemas, HTTP status mapping, and auto-generated OpenAPI/Swagger docs (`/docs`). |
| `app/streamlit_app.py` | 6-tab Streamlit frontend with live Dark/Light CSS + Plotly theme switching, blank custom Score Predictor card, hidden Deploy button, interactive charts, and CSV/JSON exports. |
| `scripts/build_notebooks.py` & `scripts/build_report.py` | Reproducible generators for `notebooks/01–03` and `reports/report.docx`. |
| `tests/` | `pytest` suite covering Pandera validation, cricket extras/dismissal math, leakage prevention, CQR bounds, MILP constraints, ZIP-slip defense, ODI reproducibility, and all FastAPI endpoints. |

---

## 3. Data Quality & Leakage-Prevention Boundaries

Every modeling task enforces strict separation of matches and official cricket scoring rules:

1. **No Match Leakage (T20I & IPL):**
   - Splits use `GroupShuffleSplit(test_size=0.20, group=match_id)` and `GroupKFold(n_splits=5)` so **zero matches** appear in both train and test.
   - Prior team strength ratings in `score_prediction.py` are updated **only after** scoring each match in chronological `id` order, smoothed toward the global mean (pseudo-count = 5).
2. **Domain-Valid Target Scopes:**
   - Score prediction trains strictly on complete 1st innings (`innings == 1`, valid overs `0–19`, `max_over >= 17` or `max_wickets >= 9`, `balls_bowled >= 30`), removing corrupt overs (`71`, `181`), 2nd-innings chases, Super Overs, and rain-outs.
   - Win probability excludes no-result, Super Over, and Duckworth-Lewis chases (`IS_Result == 1`, `IS_Superover == 0`, `Is_DuckWorthLewis == 0`).
3. **Conformalized Quantile Regression (CQR):**
   - Splits `x_train` by match group to calibrate a single additive conformal margin (`cqr_margin = 5.12`) over `q10`/`q90` quantile regressors, lifting unseen test coverage from `54.7%` → **`67.9%`**.
4. **Official Cricket Scoring Rules (IPL):**
   - Batting `Balls_Faced` excludes `wides` (keeps `noballs`); batting average excludes `retired hurt`.
   - Bowling `Legal_Balls` excludes `wides` and `noballs`; `Runs_Conceded` excludes `byes`, `legbyes`, and `penalty`; `Wickets` credits only `caught`, `bowled`, `lbw`, `stumped`, `caught and bowled`, and `hit wicket`.
   - Minimum sample thresholds (`≥150` balls faced, `≥20` overs bowled) and `Runs_Per_Innings` prevent small-sample and singleton-average distortion.

---

## 4. Inference Sequence (`POST /predict` & Score Predictor Tab)

```mermaid
sequenceDiagram
    actor User
    participant Client as Streamlit UI / HTTP Client
    participant API as api.py / score_prediction.py
    participant Model as score_predictor.joblib & quantile_models.joblib
    participant SHAP as shap.LinearExplainer

    User->>Client: Enter match state (teams, overs, runs, wickets, last 30 balls)
    Client->>API: Validate fields (Pydantic + domain rules)
    API->>API: Parse over.ball -> balls_bowled, lookup causal team strength priors
    API->>Model: Predict point total (Ridge) + dynamic q10 / q90 bounds
    Model-->>API: raw_pred, q10, q90
    API->>API: Apply CQR margin & clamp >= current_score
    API->>SHAP: Compute per-feature contributions vs background mean
    SHAP-->>API: Ranked run impacts (base_value + top contributions)
    API-->>Client: ScorePredictionResult + SHAP explanation JSON
    Client-->>User: Render forecast card, range bar & impact chart
```

---

## 5. API Contract (`src/cricket_analytics/api.py`)

| Method & Path | Purpose | Status Codes |
| :--- | :--- | :--- |
| `GET /health` | Service health check, version, and supported T20I teams. | `200` |
| `POST /predict` | 1st-innings T20I score forecast, CQR 80% range, and SHAP breakdown. | `200`, `422`, `503` |
| `POST /win-probability` | 2nd-innings IPL chase win probability and run rates. | `200`, `422`, `503` |
| `GET /matchup?batter=...&bowler=...` | Head-to-head IPL stats and phase breakdown. | `200`, `404` |
| `GET /players/{player_name}/similar?role=...&top_n=...` | Cosine-similarity player scouting. | `200`, `404` |
| `POST /squad/optimize` | MILP-solved 11-player IPL squad under overseas, WK, role, team, and budget caps. | `200`, `422`, `503` |
| `GET /venues` | Stadium scoring, chase %, and toss win % aggregates. | `200`, `503` |
| `GET /seasons` | Season-by-season run rates and Orange/Purple Cap/MVP winners. | `200`, `503` |

Interactive OpenAPI documentation is served automatically at `/docs`.

---

## 6. Key Artifacts

- **Models (`models/`):**
  - `score_predictor.joblib` — fitted `ColumnTransformer` + `Ridge(alpha=198.38)` pipeline.
  - `score_quantile_models.joblib` — `q10` & `q90` `HistGradientBoostingRegressor` quantile pipelines.
  - `score_predictor_metadata.json` — feature schema, causal team priors, CQR margin, SHAP background mean.
  - `win_prob_model.joblib` & `win_prob_metadata.json` — fitted 2nd-innings `LogisticRegression` pipeline.
- **Processed Data (`data/processed/`):** `validation_report.json`, `feature_audit.json`, `optuna_tuning.json`, `score_prediction_metrics.json`, `win_prob_metrics.json`, `t20i_replay_samples.json`, `ipl_win_prob_replays.json`, `batsmen_clusters.csv`, `bowlers_clusters.csv`, `all_rounders.csv`, `well_rounded_team.csv`, `ipl_gmm_batters.csv`, `ipl_gmm_bowlers.csv`, `ipl_phase_batters.csv`, `ipl_phase_bowlers.csv`, `ipl_partnerships.csv`, `ipl_fielding.csv`, `ipl_venue_stats.csv`, `ipl_season_trends.csv`, `ipl_team_h2h.csv`, `ipl_player_roles.csv`, `ipl_dream_xi.csv`, `odi_batsmen_clusters.csv`.

---

## 7. Security, Quality Gates & Deployment

- **Static Analysis & Linting:** `ruff check` & `ruff format --check` across `src`, `app`, `tests`, and `scripts`.
- **Security Scanning:** `bandit -c pyproject.toml -r src app scripts` (**0 issues** across `5,131` LOC, `0` `#nosec` skips).
- **Input & Archive Hardening:**
  - All dynamic HTML strings rendered in Streamlit pass through `html.escape()`.
  - `cricsheet_ingest.py` rejects absolute and `..`-containing ZIP member paths (ZIP-slip defense).
  - Models use `joblib` pipelines (legacy bare `pickle` removed) and strict validation on all API/UI inputs.
- **CI/CD:** `.github/workflows/ci.yml` executes Ruff lint, Ruff format check, Bandit scan, and `pytest` on every push and PR.
- **Containers:** `Dockerfile` runs on `python:3.11-slim` as a non-root `appuser`; `docker-compose.yml` exposes Streamlit on `:8501` and FastAPI on `:8000`.
- **Code Knowledge Graph:** Graphify AST graph (`graphify-out/graph.html`, `graph.json`, `GRAPH_REPORT.md`) reports **357 nodes, 746 edges, 17 communities, and 0 import cycles**. Top god nodes: `train_and_evaluate()`, `run_ipl_clustering()`, `run_all_ipl_insights()`, `ensure_output_dirs()`, `run_data_validation()`, `train_win_probability()`.

---

## 8. Key Design Decisions & Known Limitations

- **Why Ridge beat tree ensembles for T20I scoring:** With only `396` training matches, tree models overfit match-level variance across correlated ball rows (RF CV MAE `14.70`, HGB CV MAE `14.08` vs. Ridge `12.78`).
- **Why `Runs_Per_Innings` replaced `Batting_Avg` in K-Means:** Raw averages divide by small dismissal counts (e.g., `JEC Franklin`: 321 runs / 2 dismissals = `160.5`), creating a singleton cluster.
- **Dataset coverage:** The bundled Kaggle IPL dataset stops at **2016** and slightly under-reports some dismissal records; `cricsheet_ingest.py` enables refreshing with modern Cricsheet JSON archives.
- **Conformal coverage gap:** Even after CQR calibration on match groups, test coverage (`67.9%`) remains slightly below the nominal `80%` target due to ball-level autocorrelation within held-out matches; match-level or block-conformal calibration is a natural next improvement.
