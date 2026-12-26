"""Command-line interface for running validation, training, insights, predictions & API."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cricket_analytics.config import T20I_TEAMS
from cricket_analytics.cricsheet_ingest import ingest_cricsheet_zip
from cricket_analytics.data_validation import run_data_validation
from cricket_analytics.ipl_insights import run_all_ipl_insights
from cricket_analytics.odi_clustering import run_odi_clustering
from cricket_analytics.player_clustering import run_ipl_clustering
from cricket_analytics.score_prediction import (
    predict_score_with_explanation,
    train_and_evaluate,
)
from cricket_analytics.win_probability import train_win_probability


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cricket-analytics",
        description="End-to-end Cricket Analytics CLI by K Omkar Prasad.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate", help="Run Pandera schema & anomaly checks on all raw CSVs.")
    sub.add_parser("train", help="Clean T20I data, tune Ridge, fit quantiles & save SHAP metadata.")
    sub.add_parser("win-prob", help="Train 2nd-innings IPL chase win-probability classifier.")
    sub.add_parser("cluster", help="Compute compliant IPL stats and run scaled K-Means clustering.")
    sub.add_parser("insights", help="Build matchups, phase stats, GMM, venues, seasons & MILP XI.")
    sub.add_parser("odi", help="Run standardized ODI career batting clustering.")
    sub.add_parser("all", help="Run full end-to-end validation, training, clustering & insights.")

    ingest = sub.add_parser("ingest-cricsheet", help="Parse a local Cricsheet JSON ZIP archive.")
    ingest.add_argument("--zip-path", type=Path, required=True)
    ingest.add_argument("--output-dir", type=Path, required=True)
    ingest.add_argument("--max-matches", type=int, default=None)

    pred = sub.add_parser("predict", help="Predict final 1st-innings T20I score + SHAP breakdown.")
    pred.add_argument("--batting-team", required=True, choices=T20I_TEAMS)
    pred.add_argument("--bowling-team", required=True, choices=T20I_TEAMS)
    pred.add_argument(
        "--overs", type=float, required=True, help="Cricket overs notation (e.g. 10.3)."
    )
    pred.add_argument("--score", type=int, required=True, help="Current team score.")
    pred.add_argument("--wickets", type=int, required=True, help="Current wickets lost (0-10).")
    pred.add_argument("--prev-30-runs", type=int, required=True)
    pred.add_argument("--prev-30-wickets", type=int, required=True)
    pred.add_argument("--prev-30-dots", type=int, required=True)
    pred.add_argument("--prev-30-boundaries", type=int, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the corresponding pipeline step."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate":
        print(json.dumps(run_data_validation(), indent=2))
        return 0
    if args.command == "train":
        print(json.dumps(train_and_evaluate(), indent=2))
        return 0
    if args.command == "win-prob":
        print(json.dumps(train_win_probability(), indent=2))
        return 0
    if args.command == "cluster":
        print(json.dumps(run_ipl_clustering(), indent=2))
        return 0
    if args.command == "insights":
        print(json.dumps(run_all_ipl_insights(), indent=2))
        return 0
    if args.command == "odi":
        print(json.dumps(run_odi_clustering(), indent=2))
        return 0
    if args.command == "ingest-cricsheet":
        print(
            json.dumps(
                ingest_cricsheet_zip(args.zip_path, args.output_dir, max_matches=args.max_matches),
                indent=2,
            )
        )
        return 0
    if args.command == "all":
        results = {
            "validation": run_data_validation(),
            "score_prediction": train_and_evaluate(),
            "win_probability": train_win_probability(),
            "ipl_clustering": run_ipl_clustering(),
            "ipl_insights": run_all_ipl_insights(),
            "odi_clustering": run_odi_clustering(),
        }
        print(json.dumps(results, indent=2))
        return 0
    if args.command == "predict":
        res, explanation = predict_score_with_explanation(
            batting_team=args.batting_team,
            bowling_team=args.bowling_team,
            overs=args.overs,
            current_score=args.score,
            wickets_lost=args.wickets,
            prev_30_runs=args.prev_30_runs,
            prev_30_wickets=args.prev_30_wickets,
            prev_30_dot_balls=args.prev_30_dots,
            prev_30_boundaries=args.prev_30_boundaries,
        )
        print(json.dumps({"prediction": res.__dict__, "explanation": explanation}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
