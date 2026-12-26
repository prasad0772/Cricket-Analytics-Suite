# Graph Report - Data science project  (2026-12-26)

## Corpus Check
- 36 files · ~29,683 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 33 file(s) not represented in the graph (top: .csv 24, .joblib 3, .ipynb 3)
- WARNING: 33 of 78 files seen (42%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 357 nodes · 746 edges · 17 communities (15 shown, 2 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 12 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- numpy
- pandas
- api.py
- steps
- player_clustering.py
- test_api_and_features.py
- streamlit_app.py
- build_report.py
- build_notebooks.py
- cricket-analytics
- report_a17c2ab8.md
- Architecture — Cricket Analytics Suite (v2.0)
- predict_win_probability
- data_validation.py
- api
- hopkins_statistic

## God Nodes (most connected - your core abstractions)
1. `train_and_evaluate()` - 23 edges
2. `run_ipl_clustering()` - 17 edges
3. `run_all_ipl_insights()` - 16 edges
4. `ensure_output_dirs()` - 15 edges
5. `run_data_validation()` - 15 edges
6. `train_win_probability()` - 15 edges
7. `run_odi_clustering()` - 13 edges
8. `predict_score_with_explanation()` - 13 edges
9. `main()` - 12 edges
10. `predict_score()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `7. Security, Quality Gates & Deployment` --references--> `run_data_validation()`  [INFERRED]
  ARCHITECTURE.md → src/cricket_analytics/data_validation.py
- `7. Security, Quality Gates & Deployment` --references--> `train_and_evaluate()`  [INFERRED]
  ARCHITECTURE.md → src/cricket_analytics/score_prediction.py
- `7. Security, Quality Gates & Deployment` --references--> `ensure_output_dirs()`  [INFERRED]
  ARCHITECTURE.md → src/cricket_analytics/config.py
- `7. Security, Quality Gates & Deployment` --references--> `run_all_ipl_insights()`  [INFERRED]
  ARCHITECTURE.md → src/cricket_analytics/ipl_insights.py
- `7. Security, Quality Gates & Deployment` --references--> `run_ipl_clustering()`  [INFERRED]
  ARCHITECTURE.md → src/cricket_analytics/player_clustering.py

## Import Cycles
- None detected.

## Communities (17 total, 2 thin omitted)

### Community 0 - "numpy"
Cohesion: 0.08
Nodes (24): _add_prior_team_strengths(), build_candidate_models(), _build_feature_row(), _build_replay_samples(), _compute_phase_metrics(), _evaluate_predictions(), explain_score_prediction(), _friendly_shap_label() (+16 more)

### Community 1 - "pandas"
Cohesion: 0.11
Nodes (12): build_player_roles_table(), compute_gmm_soft_profiles(), compute_partnerships_and_fielding(), compute_phase_stats(), compute_venue_season_team_stats(), find_similar_players(), get_head_to_head_matchup(), optimize_dream_xi() (+4 more)

### Community 2 - "api.py"
Cohesion: 0.13
Nodes (11): health(), matchup_endpoint(), optimize_squad_endpoint(), predict_endpoint(), ScoreRequest, seasons_endpoint(), similar_players_endpoint(), SquadRequest (+3 more)

### Community 3 - "steps"
Cohesion: 0.12
Nodes (15): jobs, quality, name, on, pull_request, push, branches, branches (+7 more)

### Community 4 - "player_clustering.py"
Cohesion: 0.06
Nodes (19): 7. Security, Quality Gates & Deployment, _build_parser(), main(), ensure_output_dirs(), run_all_ipl_insights(), run_odi_clustering(), _assign_batter_archetypes(), _assign_bowler_archetypes() (+11 more)

### Community 5 - "test_api_and_features.py"
Cohesion: 0.10
Nodes (9): ingest_cricsheet_zip(), parse_cricsheet_match_json(), parse_overs_to_balls(), test_cricsheet_ingest_and_zip_slip_guard(), test_data_validation_passes(), test_clean_t20i_data_removes_corrupt_and_non_first_innings(), test_parse_overs_to_balls_invalid(), test_parse_overs_to_balls_valid() (+1 more)

### Community 6 - "streamlit_app.py"
Cohesion: 0.11
Nodes (9): _build_forecast_chart(), _cached_ipl_raw(), _cached_score_bundle(), _cached_wp_bundle(), _load_csv(), _load_json(), _make_bat_scatter(), _make_bowl_scatter() (+1 more)

### Community 7 - "build_report.py"
Cohesion: 0.31
Nodes (4): _add_centered_para(), _add_figure(), _add_table(), build_report()

### Community 8 - "build_notebooks.py"
Cohesion: 0.53
Nodes (5): build_ipl_notebook(), build_odi_notebook(), build_score_notebook(), main(), _setup_path_cell()

### Community 11 - "report_a17c2ab8.md"
Cohesion: 0.09
Nodes (21): 1.1 Background & Motivation, 1.2 Problem Statement & Objectives, 3.1 Software Architecture, 3.2 Technical Requirements, 7.1 T20I First-Innings Score Prediction Benchmark, 7.2 Phase-Wise Performance (Selected Model), 7.3 IPL Player Clustering & Balanced 15-Player Squad, 7.4 ODI Career Batting Clustering (+13 more)

### Community 12 - "Architecture — Cricket Analytics Suite (v2.0)"
Cohesion: 0.10
Nodes (18): 1. System Overview, 2. Package & Directory Layout, 3. Data Quality & Leakage-Prevention Boundaries, 4. Inference Sequence (`POST /predict` & Score Predictor Tab), 5. API Contract (`src/cricket_analytics/api.py`), 6. Key Artifacts, 8. Key Design Decisions & Known Limitations, Architecture — Cricket Analytics Suite (v2.0) (+10 more)

### Community 13 - "predict_win_probability"
Cohesion: 0.18
Nodes (6): build_chase_dataset(), _build_ipl_replays(), load_win_prob_model(), predict_win_probability(), WinProbResult, test_win_probability_bounds_and_terminals()

### Community 14 - "data_validation.py"
Cohesion: 0.30
Nodes (6): _dwf_schema(), _ipl_bbb_schema(), _ipl_match_schema(), _odi_schema(), run_data_validation(), _validate_one()

### Community 15 - "api"
Cohesion: 0.17
Nodes (11): build, command, ports, restart, build, command, ports, restart (+3 more)

### Community 16 - "hopkins_statistic"
Cohesion: 0.29
Nodes (3): hopkins_statistic(), test_hopkins_statistic_detects_clusters(), test_run_odi_clustering_reproducible()

## Knowledge Gaps
- **1 isolated node(s):** `cricket-analytics`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 161 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `7. Security, Quality Gates & Deployment` connect `player_clustering.py` to `numpy`, `Architecture — Cricket Analytics Suite (v2.0)`, `data_validation.py`?**
  _High betweenness centrality (0.091) - this node is a cross-community bridge._
- **What connects `cricket-analytics` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.08408953418027829 - nodes in this community are weakly interconnected._
- **Why does `Architecture — Cricket Analytics Suite (v2.0)` connect `Architecture — Cricket Analytics Suite (v2.0)` to `player_clustering.py`?**
  _High betweenness centrality (0.087) - this node is a cross-community bridge._
- **Should `pandas` be split into smaller, more focused modules?**
  _Cohesion score 0.1053763440860215 - nodes in this community are weakly interconnected._
- **Should `api.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12535612535612536 - nodes in this community are weakly interconnected._
- **Should `steps` be split into smaller, more focused modules?**
  _Cohesion score 0.125 - nodes in this community are weakly interconnected._