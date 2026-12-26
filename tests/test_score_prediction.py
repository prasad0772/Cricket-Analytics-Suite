"""Unit tests for T20I score prediction cleaning, leakage prevention, and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from cricket_analytics.score_prediction import (
    load_and_clean_t20i_data,
    load_score_model,
    parse_overs_to_balls,
    predict_score,
    train_and_evaluate,
)


def test_parse_overs_to_balls_valid() -> None:
    assert parse_overs_to_balls(0.0) == 0
    assert parse_overs_to_balls(5.0) == 30
    assert parse_overs_to_balls(10.3) == 63
    assert parse_overs_to_balls(19.5) == 119


@pytest.mark.parametrize("bad_overs", [-1.0, 20.0, 10.6, 12.9, float("nan")])
def test_parse_overs_to_balls_invalid(bad_overs: float) -> None:
    with pytest.raises(ValueError):
        parse_overs_to_balls(bad_overs)


def test_clean_t20i_data_removes_corrupt_and_non_first_innings(tmp_path) -> None:
    sample = pd.DataFrame(
        [
            # Valid complete 1st innings row at over 18
            {
                "id": 1,
                "innings": 1,
                "batting_team": "India",
                "bowling_team": "Australia",
                "overs": 5.1,
                "over": 5,
                "ball": 1,
                "total_runs": 1,
                "player_dismissed": 0,
                "total": 180,
                "total_score": 45,
                "prev_30_runs": 44,
                "prev_30_wickets": 1,
                "total_wickets": 1,
                "prev_30_dot_balls": 10,
                "prev_30_boundaries": 6,
            },
            {
                "id": 1,
                "innings": 1,
                "batting_team": "India",
                "bowling_team": "Australia",
                "overs": 18.6,
                "over": 18,
                "ball": 6,
                "total_runs": 4,
                "player_dismissed": 0,
                "total": 180,
                "total_score": 180,
                "prev_30_runs": 55,
                "prev_30_wickets": 2,
                "total_wickets": 5,
                "prev_30_dot_balls": 7,
                "prev_30_boundaries": 8,
            },
            # Corrupted over value 71 (must be dropped)
            {
                "id": 1,
                "innings": 1,
                "batting_team": "India",
                "bowling_team": "Australia",
                "overs": 71.1,
                "over": 71,
                "ball": 1,
                "total_runs": 0,
                "player_dismissed": 0,
                "total": 180,
                "total_score": 100,
                "prev_30_runs": 30,
                "prev_30_wickets": 0,
                "total_wickets": 2,
                "prev_30_dot_balls": 10,
                "prev_30_boundaries": 3,
            },
            # 2nd innings (must be dropped)
            {
                "id": 1,
                "innings": 2,
                "batting_team": "Australia",
                "bowling_team": "India",
                "overs": 10.2,
                "over": 10,
                "ball": 2,
                "total_runs": 2,
                "player_dismissed": 0,
                "total": 181,
                "total_score": 95,
                "prev_30_runs": 40,
                "prev_30_wickets": 1,
                "total_wickets": 2,
                "prev_30_dot_balls": 8,
                "prev_30_boundaries": 5,
            },
            # Severely rain-curtailed match ending in over 6 with 1 wicket (must be dropped)
            {
                "id": 2,
                "innings": 1,
                "batting_team": "England",
                "bowling_team": "Pakistan",
                "overs": 6.2,
                "over": 6,
                "ball": 2,
                "total_runs": 1,
                "player_dismissed": 0,
                "total": 52,
                "total_score": 52,
                "prev_30_runs": 42,
                "prev_30_wickets": 1,
                "total_wickets": 1,
                "prev_30_dot_balls": 11,
                "prev_30_boundaries": 5,
            },
        ]
    )
    csv_path = tmp_path / "dwf.csv"
    sample.to_csv(csv_path, index=False)

    cleaned, audit = load_and_clean_t20i_data(csv_path)
    assert audit["raw_corrupt_over_rows"] == 1
    assert audit["dropped_incomplete_matches"] == 1
    assert len(cleaned) == 2
    assert set(cleaned["innings"]) == {1}
    assert cleaned["balls_bowled"].tolist() == [31, 114]
    assert cleaned["wickets_in_hand"].tolist() == [9, 5]


def test_real_pipeline_has_zero_match_overlap() -> None:
    metrics = train_and_evaluate(save_artifacts=False)
    assert metrics["match_overlap_check"] == 0
    assert metrics["best_model"] in metrics["comparison"]


def test_predict_score_validation_and_bounds() -> None:
    model, metadata = load_score_model()
    res = predict_score(
        batting_team="India",
        bowling_team="Australia",
        overs=15.0,
        current_score=140,
        wickets_lost=3,
        prev_30_runs=55,
        prev_30_wickets=1,
        prev_30_dot_balls=6,
        prev_30_boundaries=8,
        model=model,
        metadata=metadata,
    )
    assert res.predicted_score >= res.current_score
    assert res.interval_low <= res.interval_high

    with pytest.raises(ValueError, match="must be different"):
        predict_score("India", "India", 10.0, 80, 2, 40, 1, 8, 5, model=model, metadata=metadata)
    with pytest.raises(ValueError, match="Unknown batting_team"):
        predict_score("Mars", "India", 10.0, 80, 2, 40, 1, 8, 5, model=model, metadata=metadata)
    with pytest.raises(ValueError, match="cannot exceed 30"):
        predict_score(
            "India", "Australia", 10.0, 80, 2, 40, 1, 20, 15, model=model, metadata=metadata
        )
    with pytest.raises(ValueError, match="at least 5.0"):
        predict_score("India", "Australia", 3.2, 25, 0, 25, 0, 8, 3, model=model, metadata=metadata)
