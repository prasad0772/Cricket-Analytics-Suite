"""Generate clean, reproducible, portfolio-ready Jupyter notebooks."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def _setup_path_cell() -> str:
    return (
        "from pathlib import Path\n"
        "import sys\n\n"
        "ROOT = Path.cwd().resolve().parent if Path.cwd().name == 'notebooks' else Path.cwd().resolve()\n"
        "SRC = ROOT / 'src'\n"
        "if str(SRC) not in sys.path:\n"
        "    sys.path.insert(0, str(SRC))\n"
    )


def build_score_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 01 — T20I First-Innings Score Prediction (Leakage-Free)\n\n"
            "This notebook replaces the legacy Colab notebook (`ML - Linear Regression Model.ipynb`) "
            "and fixes every major issue found during code review:\n"
            "- Filters strictly to **1st innings** (removing 2nd-innings chases and Super Overs).\n"
            "- Removes corrupted `over` values (`71`, `181`) and severely rain-curtailed innings.\n"
            "- Replaces non-linear decimal `over.ball` encoding with monotonic `balls_bowled` and `balls_remaining`.\n"
            "- Uses **`GroupShuffleSplit` by match `id` + 5-fold `GroupKFold` CV** (zero match leakage).\n"
            "- Benchmarks naive CRR projection, `LinearRegression`, `Ridge`, `RandomForest`, and `HistGradientBoosting`.\n"
            "- Computes **MAE, RMSE, R²**, and **phase-wise empirical 80% prediction intervals**."
        ),
        nbf.v4.new_code_cell(
            _setup_path_cell() + "\nimport pandas as pd\n"
            "from IPython.display import Image, display\n"
            "from cricket_analytics.config import FIGURES_DIR\n"
            "from cricket_analytics.score_prediction import (\n"
            "    load_and_clean_t20i_data,\n"
            "    predict_score,\n"
            "    train_and_evaluate,\n"
            ")"
        ),
        nbf.v4.new_markdown_cell("## 1. Load & Audit T20I Dataset"),
        nbf.v4.new_code_cell(
            "df_clean, audit = load_and_clean_t20i_data()\n"
            "pd.Series(audit, name='Value').to_frame()"
        ),
        nbf.v4.new_code_cell("df_clean.head()"),
        nbf.v4.new_markdown_cell("## 2. Match-Grouped Benchmarking & Training"),
        nbf.v4.new_code_cell(
            "metrics = train_and_evaluate(save_artifacts=True)\n"
            "print(f\"Best model (by 5-fold GroupKFold CV MAE): {metrics['best_model']}\")\n"
            "print(f\"Match overlap between train and test: {metrics['match_overlap_check']}\")\n"
            "print(f\"Legacy leaky random-split MAE reference: {metrics['leaky_row_split_lr_mae_reference']} runs\")\n\n"
            "rows = [\n"
            "    {\n"
            "        'Model': name,\n"
            "        'Test MAE': v['test']['mae'],\n"
            "        'Test RMSE': v['test']['rmse'],\n"
            "        'Test R2': v['test']['r2'],\n"
            "        'CV MAE Mean': v['cv_mae_mean'],\n"
            "        'CV MAE Std': v['cv_mae_std'],\n"
            "    }\n"
            "    for name, v in metrics['comparison'].items()\n"
            "]\n"
            "pd.DataFrame(rows)"
        ),
        nbf.v4.new_markdown_cell("## 3. Phase-Wise Error & Diagnostic Plots"),
        nbf.v4.new_code_cell("pd.DataFrame(metrics['best_model_phase_metrics']).T"),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(FIGURES_DIR / 'score_model_comparison.png')))\n"
            "display(Image(filename=str(FIGURES_DIR / 'score_residuals_and_phases.png')))"
        ),
        nbf.v4.new_markdown_cell("## 4. Sample Validated Prediction"),
        nbf.v4.new_code_cell(
            "result = predict_score(\n"
            "    batting_team='India',\n"
            "    bowling_team='Australia',\n"
            "    overs=10.3,\n"
            "    current_score=78,\n"
            "    wickets_lost=2,\n"
            "    prev_30_runs=40,\n"
            "    prev_30_wickets=1,\n"
            "    prev_30_dot_balls=9,\n"
            "    prev_30_boundaries=5,\n"
            ")\n"
            "pd.Series(result.__dict__, name='Prediction').to_frame()"
        ),
    ]
    out = NB_DIR / "01_t20i_score_prediction.ipynb"
    nbf.write(nb, out)
    return out


def build_ipl_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 02 — IPL Player Archetype Clustering (2008–2016)\n\n"
            "This notebook replaces `ipl-player-clusters.ipynb` and `ipl-player-clusters copy.ipynb`, "
            "fixing every bug found during review:\n"
            "- Excludes Super Overs (`Innings_Id > 2`), wides from balls faced, wides/no-balls from legal overs, "
            "byes/legbyes/penalty from bowler runs, and non-bowler dismissals from wickets.\n"
            "- Applies minimum sample thresholds (**>=150 balls faced**, **>=20 overs bowled**).\n"
            "- Standardizes features with `StandardScaler` so K-Means does **not** collapse into volume-only buckets.\n"
            "- Fixes the copy-paste bug that evaluated bowlers using batsmen features.\n"
            "- Fixes scatter plots (`range(1, k)` previously dropped cluster `0`).\n"
            "- Fixes `sort='True'` crash, missing `random_state`, unsorted all-rounders, and swapped `NaN` notes."
        ),
        nbf.v4.new_code_cell(
            _setup_path_cell() + "\nimport pandas as pd\n"
            "from IPython.display import Image, display\n"
            "from cricket_analytics.config import (\n"
            "    ALL_ROUNDERS_PATH,\n"
            "    BATSMEN_CLUSTERS_PATH,\n"
            "    BOWLERS_CLUSTERS_PATH,\n"
            "    FIGURES_DIR,\n"
            "    WELL_ROUNDED_TEAM_PATH,\n"
            ")\n"
            "from cricket_analytics.player_clustering import run_ipl_clustering"
        ),
        nbf.v4.new_markdown_cell("## 1. Compute Compliant Stats & Fit Scaled K-Means"),
        nbf.v4.new_code_cell(
            "metrics = run_ipl_clustering(save_artifacts=True)\n"
            "print(f\"Matches: {metrics['matches_analyzed']} | Deliveries: {metrics['deliveries_analyzed']}\")\n"
            "print(f\"Batsmen: {metrics['batsmen_count']} (silhouette={metrics['batsmen_silhouette']})\")\n"
            "print(f\"Bowlers: {metrics['bowlers_count']} (silhouette={metrics['bowlers_silhouette']})\")\n"
            "print('Batsmen clusters:', metrics['batsmen_cluster_counts'])\n"
            "print('Bowlers clusters:', metrics['bowlers_cluster_counts'])"
        ),
        nbf.v4.new_markdown_cell("## 2. Separate Elbow & Silhouette Sweeps (Batsmen vs. Bowlers)"),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(FIGURES_DIR / 'ipl_elbow_silhouette.png')))"
        ),
        nbf.v4.new_markdown_cell("## 3. All Player Clusters (0..k-1 Included)"),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(FIGURES_DIR / 'ipl_player_clusters.png')))"
        ),
        nbf.v4.new_markdown_cell("## 4. Cluster Profiles & Top Players"),
        nbf.v4.new_code_cell(
            "batsmen = pd.read_csv(BATSMEN_CLUSTERS_PATH)\n"
            "batsmen.groupby('archetype')[['Runs', 'Strike_Rate', 'Runs_Per_Innings', 'Batting_Avg', 'Boundary_Pct']].mean().round(2)"
        ),
        nbf.v4.new_code_cell(
            "bowlers = pd.read_csv(BOWLERS_CLUSTERS_PATH)\n"
            "bowlers.groupby('archetype')[['Overs', 'Wickets', 'Econ_Rate', 'Dot_Ball_Pct']].mean().round(2)"
        ),
        nbf.v4.new_markdown_cell("## 5. Ranked 15-Player Balanced Squad"),
        nbf.v4.new_code_cell("squad = pd.read_csv(WELL_ROUNDED_TEAM_PATH)\nsquad"),
        nbf.v4.new_code_cell(
            "pd.read_csv(ALL_ROUNDERS_PATH)[['Player_Name', 'Runs', 'Strike_Rate', 'Wickets', 'Econ_Rate', 'All_Round_Score']].head(10)"
        ),
    ]
    out = NB_DIR / "02_ipl_player_clustering.ipynb"
    nbf.write(nb, out)
    return out


def build_odi_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 03 — ODI Career Batting Clustering\n\n"
            "Modernized replacement for `Cricket_Model.ipynb.txt`:\n"
            "- Case-safe loading of `data/raw/Cricket.csv`.\n"
            "- Reproducible Hopkins statistic (`np.random.default_rng(42)`).\n"
            "- Silhouette-guided `k` selection instead of arbitrary `k=4`.\n"
            "- Correct feature documentation for the hierarchical dendrogram (`Ave`, `BF`, `SR`)."
        ),
        nbf.v4.new_code_cell(
            _setup_path_cell() + "\nimport pandas as pd\n"
            "from IPython.display import Image, display\n"
            "from cricket_analytics.config import FIGURES_DIR, ODI_CLUSTERS_PATH\n"
            "from cricket_analytics.odi_clustering import run_odi_clustering"
        ),
        nbf.v4.new_code_cell(
            "odi_metrics = run_odi_clustering(save_artifacts=True)\n"
            "print('Hopkins statistic:', odi_metrics['hopkins_statistic'])\n"
            "print('Selected k:', odi_metrics['selected_k'], '| Silhouette:', odi_metrics['best_silhouette'])\n"
            "pd.DataFrame(odi_metrics['k_sweep'])"
        ),
        nbf.v4.new_code_cell("display(Image(filename=str(FIGURES_DIR / 'odi_clustering.png')))"),
        nbf.v4.new_code_cell(
            "odi_df = pd.read_csv(ODI_CLUSTERS_PATH)\n"
            "odi_df.groupby('Cluster_ID')[['Mat', 'Runs', 'Ave', 'SR', '100', '50']].mean().round(2)"
        ),
    ]
    out = NB_DIR / "03_odi_batsmen_clustering.ipynb"
    nbf.write(nb, out)
    return out


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    for builder in (build_score_notebook, build_ipl_notebook, build_odi_notebook):
        path = builder()
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
