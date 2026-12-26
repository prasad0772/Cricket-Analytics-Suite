"""FastAPI REST backend exposing prediction, win probability, matchups, scouting & XI optimizer."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from cricket_analytics.config import (
    IPL_SEASON_TRENDS_PATH,
    IPL_VENUE_STATS_PATH,
    T20I_TEAMS,
)
from cricket_analytics.ipl_insights import (
    find_similar_players,
    get_head_to_head_matchup,
    optimize_dream_xi,
)
from cricket_analytics.score_prediction import predict_score_with_explanation
from cricket_analytics.win_probability import predict_win_probability

app = FastAPI(
    title="Cricket Analytics API",
    version="2.0.0",
    description=(
        "REST API by K Omkar Prasad for T20I score prediction with SHAP explanations, "
        "IPL 2nd-innings chase win probability, batter-vs-bowler matchups, similar-player "
        "scouting, and MILP Dream XI optimization."
    ),
)


class ScoreRequest(BaseModel):
    batting_team: str = Field(..., examples=["India"])
    bowling_team: str = Field(..., examples=["Australia"])
    overs: float = Field(..., ge=5.0, le=19.5, examples=[10.3])
    current_score: int = Field(..., ge=0, le=400, examples=[78])
    wickets_lost: int = Field(..., ge=0, le=10, examples=[2])
    prev_30_runs: int = Field(..., ge=0, examples=[40])
    prev_30_wickets: int = Field(..., ge=0, le=10, examples=[1])
    prev_30_dot_balls: int = Field(..., ge=0, le=30, examples=[9])
    prev_30_boundaries: int = Field(..., ge=0, le=30, examples=[5])


class WinProbRequest(BaseModel):
    batting_team: str = Field(..., examples=["MI"])
    bowling_team: str = Field(..., examples=["CSK"])
    target: int = Field(..., ge=1, le=350, examples=[175])
    current_score: int = Field(..., ge=0, le=350, examples=[110])
    wickets_lost: int = Field(..., ge=0, le=10, examples=[3])
    balls_bowled: int = Field(..., ge=0, le=120, examples=[78])


class SquadRequest(BaseModel):
    max_overseas: int = Field(default=4, ge=0, le=11)
    budget_credits: float = Field(default=105.0, ge=77.0, le=130.0)
    min_keepers: int = Field(default=1, ge=0, le=4)
    min_bowlers: int = Field(default=4, ge=0, le=8)
    min_all_rounders: int = Field(default=1, ge=0, le=5)
    max_per_team: int = Field(default=4, ge=1, le=11)


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service health status and supported T20I teams."""
    return {
        "status": "ok",
        "version": "2.0.0",
        "author": "K Omkar Prasad",
        "teams": list(T20I_TEAMS),
    }


@app.post("/predict")
def predict_endpoint(req: ScoreRequest) -> dict[str, Any]:
    """Predict final 1st-innings T20I score with dynamic quantile range and SHAP breakdown."""
    try:
        result, explanation = predict_score_with_explanation(
            batting_team=req.batting_team,
            bowling_team=req.bowling_team,
            overs=req.overs,
            current_score=req.current_score,
            wickets_lost=req.wickets_lost,
            prev_30_runs=req.prev_30_runs,
            prev_30_wickets=req.prev_30_wickets,
            prev_30_dot_balls=req.prev_30_dot_balls,
            prev_30_boundaries=req.prev_30_boundaries,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"prediction": result.__dict__, "explanation": explanation}


@app.post("/win-probability")
def win_prob_endpoint(req: WinProbRequest) -> dict[str, Any]:
    """Predict 2nd-innings IPL chase win probability."""
    try:
        res = predict_win_probability(
            batting_team=req.batting_team,
            bowling_team=req.bowling_team,
            target=req.target,
            current_score=req.current_score,
            wickets_lost=req.wickets_lost,
            balls_bowled=req.balls_bowled,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return res.__dict__


@app.get("/matchup")
def matchup_endpoint(
    batter: str = Query(..., min_length=2),
    bowler: str = Query(..., min_length=2),
) -> dict[str, Any]:
    """Return rule-compliant IPL head-to-head stats for a batter vs bowler pair."""
    try:
        return get_head_to_head_matchup(batter, bowler)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/players/{player_name}/similar")
def similar_players_endpoint(
    player_name: str,
    role: Literal["batsman", "bowler"] = "batsman",
    top_n: int = Query(default=5, ge=1, le=15),
) -> dict[str, Any]:
    """Return top-N statistically similar IPL players using cosine similarity."""
    try:
        neighbors = find_similar_players(player_name, role=role, top_n=top_n)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"player": player_name, "role": role, "similar": neighbors}


@app.post("/squad/optimize")
def optimize_squad_endpoint(req: SquadRequest) -> dict[str, Any]:
    """Solve an exact MILP optimization for a constraint-valid 11-player IPL squad."""
    try:
        xi = optimize_dream_xi(
            max_overseas=req.max_overseas,
            budget_credits=req.budget_credits,
            min_keepers=req.min_keepers,
            min_bowlers=req.min_bowlers,
            min_all_rounders=req.min_all_rounders,
            max_per_team=req.max_per_team,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "players": xi.to_dict(orient="records"),
        "total_credits": round(float(xi["Credits"].sum()), 1),
        "overseas_count": int(xi["Is_Overseas"].sum()),
        "total_value_score": round(float(xi["Value_Score"].sum()), 2),
    }


@app.get("/venues")
def venues_endpoint() -> list[dict[str, Any]]:
    """Return IPL stadium scoring, chase, and toss statistics."""
    if not IPL_VENUE_STATS_PATH.exists():
        raise HTTPException(status_code=503, detail="Run `cricket-analytics insights` first.")
    return pd.read_csv(IPL_VENUE_STATS_PATH).to_dict(orient="records")


@app.get("/seasons")
def seasons_endpoint() -> list[dict[str, Any]]:
    """Return season-by-season IPL run rates and award winners."""
    if not IPL_SEASON_TRENDS_PATH.exists():
        raise HTTPException(status_code=503, detail="Run `cricket-analytics insights` first.")
    return pd.read_csv(IPL_SEASON_TRENDS_PATH).to_dict(orient="records")
