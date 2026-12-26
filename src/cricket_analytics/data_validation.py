"""Automated Pandera schema and data-quality validation for all raw cricket CSVs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError

from cricket_analytics.config import (
    DWF_PATH,
    IPL_BALL_BY_BALL_PATH,
    IPL_MATCH_PATH,
    IPL_PLAYER_MATCH_PATH,
    IPL_PLAYER_PATH,
    IPL_SEASON_PATH,
    IPL_TEAM_PATH,
    ODI_CRICKET_PATH,
    VALIDATION_REPORT_PATH,
    ensure_output_dirs,
)


def _dwf_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "id": pa.Column(int, nullable=False),
            "innings": pa.Column(int, pa.Check.isin([1, 2, 3, 4]), nullable=False),
            "batting_team": pa.Column(str, nullable=False),
            "bowling_team": pa.Column(str, nullable=False),
            "over": pa.Column(int, nullable=False),
            "ball": pa.Column(int, pa.Check.ge(1), nullable=False),
            "total_runs": pa.Column(int, pa.Check.ge(0), nullable=False),
            "total": pa.Column(int, pa.Check.ge(0), nullable=False),
            "total_score": pa.Column(int, pa.Check.ge(0), nullable=False),
            "total_wickets": pa.Column(int, pa.Check.in_range(0, 10), nullable=False),
            "prev_30_runs": pa.Column(int, pa.Check.ge(0), nullable=False),
            "prev_30_wickets": pa.Column(int, pa.Check.in_range(0, 10), nullable=False),
            "prev_30_dot_balls": pa.Column(int, pa.Check.in_range(0, 30), nullable=False),
            "prev_30_boundaries": pa.Column(int, pa.Check.in_range(0, 30), nullable=False),
        },
        strict=False,
    )


def _ipl_bbb_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "Match_Id": pa.Column(int, nullable=False),
            "Innings_Id": pa.Column(int, pa.Check.isin([1, 2, 3, 4]), nullable=False),
            "Over_Id": pa.Column(int, pa.Check.in_range(1, 20), nullable=False),
            "Ball_Id": pa.Column(int, pa.Check.ge(1), nullable=False),
            "Team_Batting_Id": pa.Column(int, nullable=False),
            "Team_Bowling_Id": pa.Column(int, nullable=False),
            "Striker_Id": pa.Column(int, nullable=False),
            "Non_Striker_Id": pa.Column(int, nullable=False),
            "Bowler_Id": pa.Column(int, nullable=False),
        },
        strict=False,
    )


def _ipl_match_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "Match_Id": pa.Column(int, nullable=False, unique=True),
            "Team_Name_Id": pa.Column(int, nullable=False),
            "Opponent_Team_Id": pa.Column(int, nullable=False),
            "Season_Id": pa.Column(int, pa.Check.ge(1), nullable=False),
            "Venue_Name": pa.Column(str, nullable=False),
            "Toss_Decision": pa.Column(str, pa.Check.isin(["bat", "field"]), nullable=False),
            "IS_Superover": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
            "IS_Result": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
            "Is_DuckWorthLewis": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        },
        strict=False,
    )


def _odi_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "Player": pa.Column(str, nullable=False),
            "Mat": pa.Column(int, pa.Check.ge(1), nullable=False),
            "Runs": pa.Column(int, pa.Check.ge(0), nullable=False),
            "Ave": pa.Column(float, pa.Check.ge(0), nullable=False),
            "SR": pa.Column(float, pa.Check.ge(0), nullable=False),
        },
        strict=False,
    )


def _validate_one(
    name: str,
    path: Path,
    schema: pa.DataFrameSchema | None = None,
    *,
    read_kwargs: dict[str, Any] | None = None,
    anomaly_checks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "dataset": name,
        "path": str(path.name),
        "exists": path.exists(),
        "passed": False,
        "rows": 0,
        "columns": 0,
        "errors": [],
        "warnings": [],
    }
    if not path.exists():
        result["errors"].append(f"Missing file: {path}")
        return result

    kwargs = read_kwargs or {}
    df = pd.read_csv(path, **kwargs)
    result["rows"] = int(len(df))
    result["columns"] = int(len(df.columns))

    if len(df) == 0:
        result["errors"].append("Dataset is empty.")
        return result

    if schema is not None:
        try:
            schema.validate(df, lazy=False)
        except SchemaError as exc:
            result["errors"].append(str(exc)[:300])

    if anomaly_checks:
        for warning_label, fn in anomaly_checks.items():
            count = int(fn(df))
            if count > 0:
                result["warnings"].append(f"{warning_label}: {count}")

    result["passed"] = len(result["errors"]) == 0
    return result


def run_data_validation(save_report: bool = True) -> dict[str, Any]:
    """Validate all raw cricket datasets and report schema status + known data anomalies."""
    ensure_output_dirs()
    checks = [
        _validate_one(
            "T20I_Data_with_features",
            DWF_PATH,
            _dwf_schema(),
            anomaly_checks={
                "corrupt_over_gt_19": lambda d: ((d["over"] < 0) | (d["over"] > 19)).sum(),
                "extra_deliveries_ball_gt_6": lambda d: (d["ball"] > 6).sum(),
                "non_first_innings_rows": lambda d: (d["innings"] != 1).sum(),
            },
        ),
        _validate_one(
            "IPL_Ball_by_Ball",
            IPL_BALL_BY_BALL_PATH,
            _ipl_bbb_schema(),
            read_kwargs={"low_memory": False},
            anomaly_checks={
                "super_over_deliveries": lambda d: (d["Innings_Id"] > 2).sum(),
                "non_numeric_batsman_scored": lambda d: (
                    pd.to_numeric(d["Batsman_Scored"], errors="coerce").isna().sum()
                ),
            },
        ),
        _validate_one(
            "IPL_Match",
            IPL_MATCH_PATH,
            _ipl_match_schema(),
            anomaly_checks={
                "super_over_matches": lambda d: (d["IS_Superover"] == 1).sum(),
                "dwl_matches": lambda d: (d["Is_DuckWorthLewis"] == 1).sum(),
                "no_result_matches": lambda d: (d["IS_Result"] == 0).sum(),
            },
        ),
        _validate_one(
            "IPL_Player",
            IPL_PLAYER_PATH,
            anomaly_checks={
                "umpire_rows": lambda d: (d["Is_Umpire"] == 1).sum(),
                "unnamed_trailing_cols": lambda d: sum(c.startswith("Unnamed:") for c in d.columns),
            },
        ),
        _validate_one("IPL_Player_Match", IPL_PLAYER_MATCH_PATH),
        _validate_one("IPL_Team", IPL_TEAM_PATH),
        _validate_one("IPL_Season", IPL_SEASON_PATH),
        _validate_one(
            "ODI_Cricket",
            ODI_CRICKET_PATH,
            _odi_schema(),
            read_kwargs={"encoding": "ISO-8859-1"},
        ),
    ]

    summary: dict[str, Any] = {
        "total_datasets": len(checks),
        "passed_datasets": sum(1 for c in checks if c["passed"]),
        "all_passed": all(c["passed"] for c in checks),
        "total_warnings": sum(len(c["warnings"]) for c in checks),
        "checks": checks,
    }

    if save_report:
        VALIDATION_REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
