# Cricket Analytics Suite 

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![Ruff](https://img.shields.io/badge/lint%20%26%20format-Ruff-D7FF64?logo=ruff&logoColor=black)
![Bandit](https://img.shields.io/badge/security-Bandit-green)
![Graphify](https://img.shields.io/badge/code%20graph-Graphify-023e8a)

An end-to-end Cricket Analytics platform built by **K Omkar Prasad**, combining **leakage-free T20I score forecasting (Optuna + CQR + SHAP)**, **2nd-innings IPL chase win probability**, **rule-compliant IPL player scouting & GMM/K-Means archetypes**, **head-to-head matchups**, **MILP Dream XI optimization**, a **FastAPI REST backend**, a **6-tab Dark/Light Streamlit dashboard**, **Cricsheet JSON ingestion**, **Docker**, **GitHub Actions CI**, **Ruff**, **Bandit**, and a **Graphify** knowledge graph.

> **Architecture deep dive:** See [ARCHITECTURE.md](ARCHITECTURE.md) for system diagrams, leakage-prevention boundaries, API contracts, artifact inventory, and design decisions.

---

## Feature Suite

- **1st-Innings T20I Score Prediction** (`src/cricket_analytics/score_prediction.py`):
  - Pandera-audited data cleaning (`119,582` → `46,295` clean 1st-innings rows across `495` matches).
  - Strictly causal expanding prior-match team strength ratings (zero leakage).
  - **Optuna TPE** tuning on 5-fold `GroupKFold` CV (`alpha = 198.38`).
  - **Conformalized Quantile Regression (CQR)** dynamic q10–q90 bands (`cqr_margin = 5.12`, unseen-test coverage **`67.9%`** vs. `54.7%` uncalibrated).
  - **SHAP `LinearExplainer`** per-prediction factor attribution + **over-by-over T20I match replay worm**.
- **2nd-Innings IPL Chase Win Probability** (`src/cricket_analytics/win_probability.py`):
  - Leakage-free match-grouped classifier (`442` train / `111` unseen test matches, `0` overlap).
  - **LogisticRegression** (selected by CV log-loss): Test **ROC-AUC = `0.8636`**, **Log Loss = `0.4650`**, **Brier = `0.1484`**, **Accuracy = `79.28%`**.
  - Live chase gauge + **8 close IPL thriller win-probability worm replays**.
- **IPL Player Profiling, Matchups & Insights** (`player_clustering.py`, `ipl_insights.py`):
  - Official cricket scoring rules over `136,522` regulation deliveries (`577` matches, Super Overs excluded).
  - `StandardScaler` **K-Means** archetypes (`148` batters, sil = `0.3166`; `197` bowlers, sil = `0.2930`) + **Gaussian Mixture Models (GMM)** soft style probabilities.
  - **Phase splits** (Powerplay 1–6 / Middle 7–15 / Death 16–20), **batter-vs-bowler head-to-head matchups**, **percentile radar comparison**, **cosine-similarity scouting**, **batting partnerships**, **fielding leaderboard**, **29-venue scoring/chase/toss stats**, **9-season trends**, and **franchise H2H win matrix**.
  - **Constraint-aware MILP Dream XI / Fantasy Optimizer** (`scipy.optimize.milp`): `11` players, `≥1` wicketkeeper, `≤4` overseas, `4–6` batters/WK, `2–4` pure bowlers, `≥1` all-rounder, franchise cap, and budget credits (default `105.0 / 105.0` → AC Gilchrist, DPMD Jayawardene, BJ Hodge, MK Pandey, Mandeep Singh, YK Pathan, A Mishra, SL Malinga, PP Ojha, A Nehra, UT Yadav).
- **ODI Career Clustering** (`odi_clustering.py`): `79` batters, Hopkins **`0.7575`**, silhouette-selected `k=2` (`0.3682`), complete-linkage dendrogram (`Ave`, `BF`, `SR`).
- **Data Validation & Modern Ingestion** (`data_validation.py`, `cricsheet_ingest.py`): Pandera checks across all 8 raw CSVs (`8/8` passing) + ZIP-slip-guarded offline Cricsheet JSON → CSV ingestor.
- **FastAPI REST Backend** (`api.py`) with Swagger UI (`/docs`): `/health`, `/predict`, `/win-probability`, `/matchup`, `/players/{name}/similar`, `/squad/optimize`, `/venues`, `/seasons`.
- **Interactive 6-Tab Streamlit UI** (`app/streamlit_app.py`):
  - Live **Dark / Light mode** toggle and hidden Deploy button.
  - Clean **blank custom Score Predictor** form inside a single unified input card (with **Clear Inputs** button, dynamic range bar, SHAP breakdown, and JSON download).
  - Tabs: `Score Predictor`, `Chase Win %`, `IPL Players`, `Matchups & XI`, `Venues & Seasons`, `ODI & Data`.
- **Docker & CI**: `Dockerfile` (non-root `appuser`), `docker-compose.yml`, and `.github/workflows/ci.yml`.

---

## Verified Benchmarks (Match-Grouped, Zero Leakage)

### T20I First-Innings Score Prediction (`396` train / `99` unseen test matches)

| Model | Test MAE | Test RMSE | Test R² | 5-Fold GroupKFold CV MAE |
| :--- | ---: | ---: | ---: | ---: |
| Baseline (`CRR × 20`) | 18.397 | 24.614 | 0.4764 | — |
| LinearRegression | 15.615 | 20.538 | 0.6355 | 12.826 ± 0.894 |
| **Ridge (Optuna `α=198.38`)** | **15.594** | **20.479** | **0.6376** | **12.777 ± 0.965** |
| HistGradientBoosting | 16.532 | 21.689 | 0.5934 | 14.083 ± 1.651 |
| RandomForest | 17.005 | 22.434 | 0.5650 | 14.700 ± 1.538 |

*Reference: A naive row-level random split yields an optimistically biased `12.726` MAE due to match leakage.*

### IPL 2nd-Innings Win Probability (`442` train / `111` unseen test matches)

| Model | Test ROC-AUC | Test Log Loss | Test Brier | Test Accuracy | CV Log Loss |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **LogisticRegression** | **0.8636** | **0.4650** | **0.1484** | **79.28%** | **0.4647** |
| HistGradientBoosting | 0.8683 | 0.4521 | 0.1472 | 78.01% | 0.4978 |

---

## Repository Structure

```text
├── .github/workflows/ci.yml   # GitHub Actions: Ruff, Bandit, pytest
├── .streamlit/config.toml     # Minimal toolbar (no Deploy button) & dark base theme
├── app/streamlit_app.py       # 6-tab Dark/Light Streamlit dashboard
├── data/
│   ├── raw/                   # T20I, IPL (6 CSVs), and ODI source CSVs
│   └── processed/             # Generated cluster CSVs, audit & metric JSONs
├── graphify-out/              # Local AST knowledge graph (graph.html, graph.json, GRAPH_REPORT.md)
├── models/                    # Saved joblib pipelines & JSON metadata
├── notebooks/                 # Executed walkthrough notebooks (01–03)
├── scripts/build_notebooks.py # Reproducible notebook generator
├── src/cricket_analytics/     # Core package, CLI, and FastAPI backend
├── tests/                     # 18 automated unit & integration tests
├── ARCHITECTURE.md            # System architecture, diagrams & API contracts
├── Dockerfile                 # Non-root production container
├── docker-compose.yml         # Runs Streamlit (:8501) + FastAPI (:8000)
├── LICENSE                    # MIT License
├── pyproject.toml             # Package metadata, Ruff, Bandit, pytest config
└── requirements.txt           # Runtime dependencies
```

---

## Quickstart

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install package with dev/quality tools
pip install -e ".[dev]"

# 3. Run the complete v2.0 pipeline
cricket-analytics all

# 4. Launch the 6-tab Streamlit dashboard (Dark & Light modes)
streamlit run app/streamlit_app.py

# 5. Launch the FastAPI REST server (Swagger UI at http://localhost:8000/docs)
uvicorn cricket_analytics.api:app --reload

# 6. Or run both services with Docker Compose
docker compose up --build
```

## Quality, Security & Code Graph

```powershell
ruff check src app tests scripts            # Linting
ruff format --check src app tests scripts   # Formatting
bandit -c pyproject.toml -r src app scripts # Security scan (0 issues, 5,131 LOC)
pytest                                      # 18 unit & API tests
graphify update . --force                   # Rebuild knowledge graph in graphify-out/
```

---

## Resume Highlights

- Built a modular, containerized cricket analytics platform (**Python, scikit-learn, FastAPI, Streamlit, Docker**) featuring leakage-free T20I score prediction (`GroupShuffleSplit` + 5-fold `GroupKFold`, Optuna TPE, CQR intervals, SHAP explanations) and 2nd-innings IPL win probability (`0.8636` ROC-AUC, `79.3%` accuracy across 111 unseen matches).
- Engineered rule-compliant IPL analytics over **136,522 deliveries (577 matches)** — K-Means + GMM soft archetypes, phase splits, head-to-head matchups, cosine-similarity scouting, and an exact **MILP Dream XI optimizer** (`scipy.optimize.milp`).
- Enforced production hygiene with **Pandera** validation (`8/8` CSVs), ZIP-slip-safe Cricsheet ingestion, **pytest** (`18` tests), **Ruff**, **Bandit** (`0` findings), **GitHub Actions CI**, and a **Graphify** knowledge graph (`357` nodes, `746` edges, `17` communities, `0` import cycles).

---

## Author & Attribution

- **Author:** K Omkar Prasad
- **License:** MIT — see [LICENSE](LICENSE)
- **Public datasets:** Cricsheet-derived T20I ball-by-ball records, Kaggle IPL Complete Dataset (`2008–2016`), and ESPNcricinfo ODI career batting aggregates.
