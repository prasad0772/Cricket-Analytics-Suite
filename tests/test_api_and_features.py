"""Tests for FastAPI endpoints, win probability, IPL insights, validation, and Cricsheet ingest."""

from __future__ import annotations

import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from cricket_analytics.api import app
from cricket_analytics.cricsheet_ingest import ingest_cricsheet_zip
from cricket_analytics.data_validation import run_data_validation
from cricket_analytics.ipl_insights import (
    find_similar_players,
    get_head_to_head_matchup,
    optimize_dream_xi,
)
from cricket_analytics.win_probability import predict_win_probability


def test_data_validation_passes() -> None:
    report = run_data_validation(save_report=False)
    assert report["total_datasets"] == 8
    assert report["all_passed"] is True


def test_win_probability_bounds_and_terminals() -> None:
    won = predict_win_probability(
        "MI", "CSK", target=150, current_score=150, wickets_lost=4, balls_bowled=110
    )
    assert won.batting_win_prob == 100.0
    lost = predict_win_probability(
        "MI", "CSK", target=150, current_score=140, wickets_lost=10, balls_bowled=110
    )
    assert lost.batting_win_prob == 0.0
    live = predict_win_probability(
        "MI", "CSK", target=175, current_score=110, wickets_lost=3, balls_bowled=78
    )
    assert 0.0 <= live.batting_win_prob <= 100.0
    assert abs((live.batting_win_prob + live.bowling_win_prob) - 100.0) <= 0.2


def test_matchup_similar_and_milp_xi() -> None:
    mu = get_head_to_head_matchup("V Kohli", "SL Malinga")
    assert mu["balls"] > 0
    assert mu["runs"] >= 0

    sims = find_similar_players("V Kohli", role="batsman", top_n=5)
    assert len(sims) == 5
    assert all(s["player_name"] != "V Kohli" for s in sims)

    xi = optimize_dream_xi(max_overseas=4, budget_credits=105.0, min_keepers=1)
    assert len(xi) == 11
    assert int(xi["Is_Overseas"].sum()) <= 4
    assert int(xi["Is_Keeper"].sum()) >= 1
    assert float(xi["Credits"].sum()) <= 105.0 + 1e-6


def test_cricsheet_ingest_and_zip_slip_guard(tmp_path) -> None:
    sample_match = {
        "info": {
            "teams": ["Alpha", "Beta"],
            "dates": ["2025-04-01"],
            "season": "2025",
            "venue": "Test Ground",
            "city": "Bengaluru",
            "toss": {"winner": "Alpha", "decision": "bat"},
            "outcome": {"winner": "Alpha", "by": {"runs": 10}},
        },
        "innings": [
            {
                "team": "Alpha",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "A1",
                                "non_striker": "A2",
                                "bowler": "B1",
                                "runs": {"batter": 4, "extras": 0, "total": 4},
                            },
                            {
                                "batter": "A1",
                                "non_striker": "A2",
                                "bowler": "B1",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                                "wickets": [{"kind": "bowled", "player_out": "A1"}],
                            },
                        ],
                    }
                ],
            }
        ],
    }
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("12345.json", json.dumps(sample_match))

    stats = ingest_cricsheet_zip(good_zip, tmp_path / "out")
    assert stats == {"matches": 1, "deliveries": 2, "players": 3, "teams": 2}

    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.json", json.dumps(sample_match))
    with pytest.raises(ValueError, match="Unsafe zip member path"):
        ingest_cricsheet_zip(bad_zip, tmp_path / "out2")


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["author"] == "K Omkar Prasad"

    r_pred = client.post(
        "/predict",
        json={
            "batting_team": "India",
            "bowling_team": "Australia",
            "overs": 10.3,
            "current_score": 78,
            "wickets_lost": 2,
            "prev_30_runs": 40,
            "prev_30_wickets": 1,
            "prev_30_dot_balls": 9,
            "prev_30_boundaries": 5,
        },
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["prediction"]["predicted_score"] >= 78
    assert len(body["explanation"]["contributions"]) > 0

    r_wp = client.post(
        "/win-probability",
        json={
            "batting_team": "MI",
            "bowling_team": "CSK",
            "target": 175,
            "current_score": 110,
            "wickets_lost": 3,
            "balls_bowled": 78,
        },
    )
    assert r_wp.status_code == 200
    assert 0 <= r_wp.json()["batting_win_prob"] <= 100

    assert client.get("/matchup?batter=V%20Kohli&bowler=SL%20Malinga").status_code == 200
    assert client.get("/players/V%20Kohli/similar?role=batsman&top_n=3").status_code == 200
    assert (
        client.post(
            "/squad/optimize", json={"max_overseas": 4, "budget_credits": 105.0}
        ).status_code
        == 200
    )
    assert client.get("/venues").status_code == 200
    assert client.get("/seasons").status_code == 200
