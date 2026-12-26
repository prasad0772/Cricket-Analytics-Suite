"""Advanced IPL analytics: matchups, phase splits, GMM, similarity, MILP XI, venues & seasons."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from cricket_analytics.config import (
    ALL_ROUNDERS_PATH,
    BATSMEN_CLUSTERS_PATH,
    BOWLER_DISMISSAL_TYPES,
    BOWLERS_CLUSTERS_PATH,
    ILLEGAL_DELIVERY_EXTRAS,
    IPL_DREAM_XI_PATH,
    IPL_FIELDING_PATH,
    IPL_GMM_BATTERS_PATH,
    IPL_GMM_BOWLERS_PATH,
    IPL_INSIGHTS_SUMMARY_PATH,
    IPL_MATCH_PATH,
    IPL_PARTNERSHIPS_PATH,
    IPL_PHASE_BATTERS_PATH,
    IPL_PHASE_BOWLERS_PATH,
    IPL_PLAYER_MATCH_PATH,
    IPL_PLAYER_ROLES_PATH,
    IPL_SEASON_PATH,
    IPL_SEASON_TRENDS_PATH,
    IPL_TEAM_H2H_PATH,
    IPL_TEAM_PATH,
    IPL_VENUE_STATS_PATH,
    NON_BOWLER_EXTRAS,
    RANDOM_STATE,
    ensure_output_dirs,
)
from cricket_analytics.player_clustering import (
    BATSMEN_CLUSTER_FEATURES,
    BOWLERS_CLUSTER_FEATURES,
    load_and_clean_ipl_data,
)


def _phase_label(over_id: int) -> str:
    if over_id <= 6:
        return "Powerplay (1-6)"
    if over_id <= 15:
        return "Middle (7-15)"
    return "Death (16-20)"


def compute_phase_stats(
    bbb: pd.DataFrame, players: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Powerplay / Middle / Death stats for batters and bowlers."""
    df = bbb.copy()
    df["Phase"] = df["Over_Id"].map(_phase_label)
    df["is_ball_faced"] = (df["Extra_Type"] != "wides").astype(int)
    df["is_legal_ball"] = (~df["Extra_Type"].isin(ILLEGAL_DELIVERY_EXTRAS)).astype(int)
    df["is_boundary"] = df["Batsman_Scored"].isin([4, 6]).astype(int)
    df["bowler_runs"] = df["Batsman_Scored"] + np.where(
        ~df["Extra_Type"].isin(NON_BOWLER_EXTRAS), df["Extra_Runs"], 0
    )
    df["is_bowler_wicket"] = df["Dissimal_Type"].isin(BOWLER_DISMISSAL_TYPES).astype(int)
    df["is_dot_bowl"] = ((df["is_legal_ball"] == 1) & (df["bowler_runs"] == 0)).astype(int)

    bat_phase = (
        df.groupby(["Striker_Id", "Phase"], as_index=False)
        .agg(
            Runs=("Batsman_Scored", "sum"),
            Balls_Faced=("is_ball_faced", "sum"),
            Boundaries=("is_boundary", "sum"),
            Avg_Position=("Striker_Batting_Position", "mean"),
        )
        .rename(columns={"Striker_Id": "Player_Id"})
    )
    bat_phase = bat_phase[bat_phase["Balls_Faced"] >= 30].copy()
    bat_phase["Strike_Rate"] = (bat_phase["Runs"] * 100.0 / bat_phase["Balls_Faced"]).round(2)
    bat_phase["Boundary_Pct"] = (bat_phase["Boundaries"] * 100.0 / bat_phase["Balls_Faced"]).round(
        2
    )
    bat_phase["Avg_Position"] = bat_phase["Avg_Position"].round(1)
    bat_phase = bat_phase.merge(
        players[["Player_Id", "Player_Name", "Country"]], on="Player_Id", how="left"
    )

    bowl_phase = (
        df.groupby(["Bowler_Id", "Phase"], as_index=False)
        .agg(
            Runs_Conceded=("bowler_runs", "sum"),
            Legal_Balls=("is_legal_ball", "sum"),
            Wickets=("is_bowler_wicket", "sum"),
            Dot_Balls=("is_dot_bowl", "sum"),
        )
        .rename(columns={"Bowler_Id": "Player_Id"})
    )
    bowl_phase["Overs"] = (bowl_phase["Legal_Balls"] / 6.0).round(1)
    bowl_phase = bowl_phase[bowl_phase["Overs"] >= 5].copy()
    bowl_phase["Econ_Rate"] = (bowl_phase["Runs_Conceded"] * 6.0 / bowl_phase["Legal_Balls"]).round(
        2
    )
    bowl_phase["Dot_Ball_Pct"] = (
        bowl_phase["Dot_Balls"] * 100.0 / bowl_phase["Legal_Balls"]
    ).round(2)
    bowl_phase = bowl_phase.merge(
        players[["Player_Id", "Player_Name", "Country"]], on="Player_Id", how="left"
    )
    return bat_phase.reset_index(drop=True), bowl_phase.reset_index(drop=True)


def compute_partnerships_and_fielding(
    bbb: pd.DataFrame, players: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute top batting partnerships (using Non_Striker_Id) and fielding impact stats."""
    name_map = dict(zip(players["Player_Id"], players["Player_Name"], strict=False))
    df = bbb.copy()
    df["total_runs"] = df["Batsman_Scored"] + df["Extra_Runs"]
    df["is_ball_faced"] = (df["Extra_Type"] != "wides").astype(int)
    p1 = np.minimum(df["Striker_Id"].to_numpy(), df["Non_Striker_Id"].to_numpy())
    p2 = np.maximum(df["Striker_Id"].to_numpy(), df["Non_Striker_Id"].to_numpy())
    df["Pair_A"] = p1
    df["Pair_B"] = p2

    pairs = (
        df.groupby(["Pair_A", "Pair_B"], as_index=False)
        .agg(
            Runs=("total_runs", "sum"),
            Balls=("is_ball_faced", "sum"),
            Matches=("Match_Id", "nunique"),
        )
        .sort_values("Runs", ascending=False)
        .head(100)
        .copy()
    )
    pairs["Player_1"] = pairs["Pair_A"].map(name_map).fillna("Unknown")
    pairs["Player_2"] = pairs["Pair_B"].map(name_map).fillna("Unknown")
    pairs["Partnership"] = pairs["Player_1"] + " & " + pairs["Player_2"]
    pairs["Run_Rate"] = np.where(
        pairs["Balls"] > 0, (pairs["Runs"] * 6.0 / pairs["Balls"]).round(2), 0.0
    )
    pairs = pairs[["Partnership", "Player_1", "Player_2", "Matches", "Runs", "Balls", "Run_Rate"]]

    # Fielding leaderboard from Fielder_Id
    fld = df.copy()
    fld["Fielder_Id"] = pd.to_numeric(fld["Fielder_Id"], errors="coerce")
    fld = fld[fld["Fielder_Id"].notna() & (fld["Dissimal_Type"] != "")].copy()
    fld["Fielder_Id"] = fld["Fielder_Id"].astype(int)
    fld["is_catch"] = (fld["Dissimal_Type"] == "caught").astype(int)
    fld["is_run_out"] = (fld["Dissimal_Type"] == "run out").astype(int)
    fld["is_stumping"] = (fld["Dissimal_Type"] == "stumped").astype(int)

    fielding = (
        fld.groupby("Fielder_Id", as_index=False)
        .agg(
            Catches=("is_catch", "sum"),
            Run_Outs=("is_run_out", "sum"),
            Stumpings=("is_stumping", "sum"),
        )
        .rename(columns={"Fielder_Id": "Player_Id"})
    )
    fielding["Total_Dismissals"] = (
        fielding["Catches"] + fielding["Run_Outs"] + fielding["Stumpings"]
    )
    fielding = fielding.merge(
        players[["Player_Id", "Player_Name", "Country"]], on="Player_Id", how="left"
    )
    fielding = (
        fielding.sort_values("Total_Dismissals", ascending=False).head(50).reset_index(drop=True)
    )
    return pairs.reset_index(drop=True), fielding


def compute_venue_season_team_stats(
    bbb: pd.DataFrame, players: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute stadium scoring/toss/chase stats, season trends, and franchise H2H win matrix."""
    matches = pd.read_csv(IPL_MATCH_PATH)
    teams = pd.read_csv(IPL_TEAM_PATH)
    seasons = pd.read_csv(IPL_SEASON_PATH)

    code_map = dict(zip(teams["Team_Id"], teams["Team_Short_Code"], strict=False))
    player_map = dict(zip(players["Player_Id"], players["Player_Name"], strict=False))

    df = bbb.copy()
    df["total_runs"] = df["Batsman_Scored"] + df["Extra_Runs"]
    df["is_legal_ball"] = (~df["Extra_Type"].isin(ILLEGAL_DELIVERY_EXTRAS)).astype(int)

    inn1 = (
        df[df["Innings_Id"] == 1]
        .groupby("Match_Id", as_index=False)
        .agg(inn1_runs=("total_runs", "sum"), inn1_balls=("is_legal_ball", "sum"))
    )
    m = matches.merge(inn1, on="Match_Id", how="left")
    m["chasing_won"] = np.where(m["Win_Type"] == "by wickets", 1, 0)
    m["toss_won_match"] = np.where(m["Toss_Winner_Id"] == m["Match_Winner_Id"], 1, 0)
    m["valid_result"] = (m["IS_Result"] == 1) & (m["IS_Superover"] == 0)

    venue_stats = (
        m[m["valid_result"]]
        .groupby("Venue_Name", as_index=False)
        .agg(
            Matches=("Match_Id", "count"),
            City=("City_Name", "first"),
            Avg_1st_Innings=("inn1_runs", "mean"),
            Chase_Win_Pct=("chasing_won", lambda s: round(float(s.mean()) * 100.0, 1)),
            Toss_Win_Match_Pct=("toss_won_match", lambda s: round(float(s.mean()) * 100.0, 1)),
        )
    )
    venue_stats = venue_stats[venue_stats["Matches"] >= 5].copy()
    venue_stats["Avg_1st_Innings"] = venue_stats["Avg_1st_Innings"].round(1)
    venue_stats = venue_stats.sort_values("Matches", ascending=False).reset_index(drop=True)

    # Season trends
    season_rr = (
        df.groupby("Match_Id", as_index=False)
        .agg(match_runs=("total_runs", "sum"), match_balls=("is_legal_ball", "sum"))
        .merge(matches[["Match_Id", "Season_Id"]], on="Match_Id", how="left")
        .groupby("Season_Id", as_index=False)
        .agg(
            Matches=("Match_Id", "nunique"),
            Total_Runs=("match_runs", "sum"),
            Total_Balls=("match_balls", "sum"),
        )
    )
    season_rr["Avg_Run_Rate"] = (season_rr["Total_Runs"] * 6.0 / season_rr["Total_Balls"]).round(2)
    season_trends = seasons.merge(season_rr, on="Season_Id", how="left")
    season_trends["Orange_Cap"] = season_trends["Orange_Cap_Id"].map(player_map).fillna("Unknown")
    season_trends["Purple_Cap"] = season_trends["Purple_Cap_Id"].map(player_map).fillna("Unknown")
    season_trends["MVP"] = season_trends["Man_of_the_Series_Id"].map(player_map).fillna("Unknown")
    season_trends = season_trends[
        ["Season_Year", "Matches", "Total_Runs", "Avg_Run_Rate", "Orange_Cap", "Purple_Cap", "MVP"]
    ].reset_index(drop=True)

    # Team H2H win counts
    valid_m = m[m["valid_result"] & m["Match_Winner_Id"].notna()].copy()
    valid_m["Winner"] = valid_m["Match_Winner_Id"].map(code_map)
    valid_m["Loser_Id"] = np.where(
        valid_m["Match_Winner_Id"] == valid_m["Team_Name_Id"],
        valid_m["Opponent_Team_Id"],
        valid_m["Team_Name_Id"],
    )
    valid_m["Loser"] = valid_m["Loser_Id"].map(code_map)
    h2h = pd.crosstab(valid_m["Winner"], valid_m["Loser"]).reset_index()
    return venue_stats, season_trends, h2h


def compute_gmm_soft_profiles(
    batsmen: pd.DataFrame,
    bowlers: pd.DataFrame,
    n_components: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit Gaussian Mixture Models for soft/probabilistic player archetype assignments."""
    outputs: list[pd.DataFrame] = []
    for df, features in (
        (batsmen, BATSMEN_CLUSTER_FEATURES),
        (bowlers, BOWLERS_CLUSTER_FEATURES),
    ):
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(df[list(features)])
        gmm = GaussianMixture(
            n_components=n_components,
            covariance_type="full",
            n_init=10,
            random_state=RANDOM_STATE,
        )
        gmm.fit(x_scaled)
        probs = gmm.predict_proba(x_scaled)

        # Map each GMM component to the dominant K-Means archetype label
        hard_preds = probs.argmax(axis=1)
        comp_names: dict[int, str] = {}
        for comp_id in range(n_components):
            mask = hard_preds == comp_id
            if np.any(mask):
                comp_names[comp_id] = str(df.iloc[mask]["archetype"].mode().iloc[0])
            else:
                comp_names[comp_id] = f"Profile {comp_id + 1}"

        # Make component column names unique if two components share a mode
        seen: dict[str, int] = {}
        col_names: list[str] = []
        for cid in range(n_components):
            base = comp_names[cid]
            seen[base] = seen.get(base, 0) + 1
            col_names.append(base if seen[base] == 1 else f"{base} ({seen[base]})")

        prof = df[["Player_Id", "Player_Name", "Country", "archetype"]].copy()
        for j, cname in enumerate(col_names):
            prof[f"prob_{cname}"] = np.round(probs[:, j] * 100.0, 1)
        prof["Top_Confidence_Pct"] = np.round(probs.max(axis=1) * 100.0, 1)
        outputs.append(prof.reset_index(drop=True))
    return outputs[0], outputs[1]


def build_player_roles_table(
    batsmen: pd.DataFrame, bowlers: pd.DataFrame, all_rounders: pd.DataFrame
) -> pd.DataFrame:
    """Tag players with wicketkeeper, captain, overseas, franchise, and synthetic value credit."""
    pm = pd.read_csv(IPL_PLAYER_MATCH_PATH)
    teams = pd.read_csv(IPL_TEAM_PATH)
    team_map = dict(zip(teams["Team_Id"], teams["Team_Short_Code"], strict=False))

    keeper_ids = set(pm.loc[pm["Is_Keeper"] == 1, "Player_Id"].unique().tolist())
    captain_matches = pm.groupby("Player_Id")["Is_Captain"].sum().to_dict()
    latest_team = (
        pm.sort_values("Match_Id")
        .groupby("Player_Id")["Team_Id"]
        .last()
        .map(team_map)
        .fillna("UNK")
        .to_dict()
    )

    ar_ids = set(all_rounders["Player_Id"].tolist())
    bat_map = batsmen.set_index("Player_Id").to_dict("index")
    bowl_map = bowlers.set_index("Player_Id").to_dict("index")
    ar_map = all_rounders.set_index("Player_Id").to_dict("index")

    def _norm(val: float, lo: float, hi: float) -> float:
        return 0.5 if hi <= lo else (val - lo) / (hi - lo)

    bat_r_lo, bat_r_hi = float(batsmen["Runs"].min()), float(batsmen["Runs"].max())
    bat_sr_lo, bat_sr_hi = float(batsmen["Strike_Rate"].min()), float(batsmen["Strike_Rate"].max())
    bw_w_lo, bw_w_hi = float(bowlers["Wickets"].min()), float(bowlers["Wickets"].max())
    bw_e_lo, bw_e_hi = float(bowlers["Econ_Rate"].min()), float(bowlers["Econ_Rate"].max())

    all_ids = sorted(set(bat_map) | set(bowl_map))
    rows: list[dict[str, Any]] = []
    for pid in all_ids:
        is_bat = pid in bat_map
        is_bowl = pid in bowl_map
        is_ar = pid in ar_ids
        is_wk = pid in keeper_ids

        ref = bat_map[pid] if is_bat else bowl_map[pid]
        country = str(ref.get("Country", "Unknown"))
        name = str(ref.get("Player_Name", "Unknown"))
        if is_ar:
            role = "All-Rounder"
            value = float(ar_map[pid]["All_Round_Score"]) * 100.0
        elif is_wk and is_bat:
            role = "Wicketkeeper"
            value = (
                0.55 * _norm(float(ref["Runs"]), bat_r_lo, bat_r_hi)
                + 0.45 * _norm(float(ref["Strike_Rate"]), bat_sr_lo, bat_sr_hi)
            ) * 100.0
        elif is_bat:
            role = "Batsman"
            value = (
                0.55 * _norm(float(ref["Runs"]), bat_r_lo, bat_r_hi)
                + 0.45 * _norm(float(ref["Strike_Rate"]), bat_sr_lo, bat_sr_hi)
            ) * 100.0
        else:
            role = "Bowler"
            value = (
                0.55 * _norm(float(ref["Wickets"]), bw_w_lo, bw_w_hi)
                + 0.45 * (1.0 - _norm(float(ref["Econ_Rate"]), bw_e_lo, bw_e_hi))
            ) * 100.0

        # Fair fantasy credit price scaled cleanly from value (7.0 to 11.5)
        credits = round(7.0 + min(4.5, max(0.0, value / 20.0)), 1)
        rows.append(
            {
                "Player_Id": int(pid),
                "Player_Name": name,
                "Country": country,
                "Is_Overseas": int(country.strip().lower() != "india"),
                "Is_Keeper": int(is_wk),
                "Captain_Matches": int(captain_matches.get(pid, 0)),
                "Team": str(latest_team.get(pid, "UNK")),
                "Primary_Role": role,
                "Can_Bat": int(is_bat),
                "Can_Bowl": int(is_bowl),
                "Runs": int(bat_map[pid]["Runs"]) if is_bat else 0,
                "Strike_Rate": float(bat_map[pid]["Strike_Rate"]) if is_bat else 0.0,
                "Wickets": int(bowl_map[pid]["Wickets"]) if is_bowl else 0,
                "Econ_Rate": float(bowl_map[pid]["Econ_Rate"]) if is_bowl else 0.0,
                "Value_Score": round(value, 2),
                "Credits": credits,
            }
        )
    return pd.DataFrame(rows).sort_values("Value_Score", ascending=False).reset_index(drop=True)


def optimize_dream_xi(
    roles_df: pd.DataFrame | None = None,
    *,
    max_overseas: int = 4,
    budget_credits: float = 105.0,
    min_keepers: int = 1,
    min_bowlers: int = 4,
    min_all_rounders: int = 1,
    max_per_team: int = 4,
) -> pd.DataFrame:
    """Solve an exact MILP optimization picking the best constraint-valid 11-player IPL XI."""
    if roles_df is None:
        if not IPL_PLAYER_ROLES_PATH.exists():
            raise FileNotFoundError("Player roles table missing. Run `cricket-analytics insights`.")
        roles_df = pd.read_csv(IPL_PLAYER_ROLES_PATH)

    df = roles_df.reset_index(drop=True)
    n = len(df)
    objective = -df["Value_Score"].to_numpy(dtype=float)  # milp minimizes

    constraints_a: list[np.ndarray] = []
    lb: list[float] = []
    ub: list[float] = []

    # Exactly 11 players
    constraints_a.append(np.ones(n))
    lb.append(11)
    ub.append(11)

    # Overseas cap
    constraints_a.append(df["Is_Overseas"].to_numpy(dtype=float))
    lb.append(0)
    ub.append(float(max_overseas))

    # Minimum wicketkeepers
    constraints_a.append(df["Is_Keeper"].to_numpy(dtype=float))
    lb.append(float(min_keepers))
    ub.append(3.0)

    # Minimum pure bowlers + all-rounders (and cap pure bowlers for T20 balance)
    can_bowl = df["Can_Bowl"].to_numpy(dtype=float)
    constraints_a.append(can_bowl)
    lb.append(float(min_bowlers))
    ub.append(7.0)

    is_pure_bowl = (df["Primary_Role"] == "Bowler").to_numpy(dtype=float)
    constraints_a.append(is_pure_bowl)
    lb.append(2.0)
    ub.append(4.0)

    # Minimum specialist batters + wicketkeepers so XI is batting-balanced
    is_bat_or_wk = df["Primary_Role"].isin(["Batsman", "Wicketkeeper"]).to_numpy(dtype=float)
    constraints_a.append(is_bat_or_wk)
    lb.append(4.0)
    ub.append(6.0)

    # Minimum all-rounders
    is_ar = (df["Primary_Role"] == "All-Rounder").to_numpy(dtype=float)
    constraints_a.append(is_ar)
    lb.append(float(min_all_rounders))
    ub.append(5.0)

    # Budget constraint
    constraints_a.append(df["Credits"].to_numpy(dtype=float))
    lb.append(0.0)
    ub.append(float(budget_credits))

    # Max players from one franchise
    for tm in sorted(df["Team"].unique()):
        vec = (df["Team"] == tm).to_numpy(dtype=float)
        if vec.sum() > max_per_team:
            constraints_a.append(vec)
            lb.append(0.0)
            ub.append(float(max_per_team))

    result = milp(
        c=objective,
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(np.vstack(constraints_a), lb, ub),
    )
    if not result.success or result.x is None:
        raise ValueError(
            "No feasible 11-player squad satisfies these constraints. Try increasing budget or overseas cap."
        )

    picked = (
        df[result.x > 0.5]
        .copy()
        .sort_values(["Primary_Role", "Value_Score"], ascending=[True, False])
    )
    # Captain heuristic: highest value among experienced captains, else highest Value_Score
    cap_candidates = picked[picked["Captain_Matches"] >= 5]
    cap_idx = (
        cap_candidates["Value_Score"].idxmax()
        if not cap_candidates.empty
        else picked["Value_Score"].idxmax()
    )
    picked["Captain"] = np.where(picked.index == cap_idx, "C", "")
    return picked.reset_index(drop=True)


def get_head_to_head_matchup(
    batter_name: str,
    bowler_name: str,
    bbb: pd.DataFrame | None = None,
    players: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute rule-compliant head-to-head stats for a specific batter vs bowler pair."""
    if bbb is None or players is None:
        bbb, players = load_and_clean_ipl_data()

    b_rows = players[players["Player_Name"] == batter_name]
    w_rows = players[players["Player_Name"] == bowler_name]
    if b_rows.empty:
        raise ValueError(f"Unknown batter: {batter_name!r}")
    if w_rows.empty:
        raise ValueError(f"Unknown bowler: {bowler_name!r}")

    bid = int(b_rows["Player_Id"].iloc[0])
    wid = int(w_rows["Player_Id"].iloc[0])
    sub = bbb[(bbb["Striker_Id"] == bid) & (bbb["Bowler_Id"] == wid)].copy()
    if sub.empty:
        return {
            "batter": batter_name,
            "bowler": bowler_name,
            "balls": 0,
            "runs": 0,
            "strike_rate": 0.0,
            "dismissals": 0,
            "fours": 0,
            "sixes": 0,
            "dot_pct": 0.0,
            "phases": [],
        }

    sub["is_ball_faced"] = (sub["Extra_Type"] != "wides").astype(int)
    sub["is_dismissal"] = (
        sub["Dissimal_Type"].isin(BOWLER_DISMISSAL_TYPES) & (sub["Player_dissimal_Id"] == bid)
    ).astype(int)
    sub["is_dot"] = ((sub["is_ball_faced"] == 1) & (sub["Batsman_Scored"] == 0)).astype(int)
    sub["Phase"] = sub["Over_Id"].map(_phase_label)

    balls = int(sub["is_ball_faced"].sum())
    runs = int(sub["Batsman_Scored"].sum())
    dismissals = int(sub["is_dismissal"].sum())
    dots = int(sub["is_dot"].sum())
    fours = int((sub["Batsman_Scored"] == 4).sum())
    sixes = int((sub["Batsman_Scored"] == 6).sum())

    phases: list[dict[str, Any]] = []
    for phase_name in ("Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"):
        ps = sub[sub["Phase"] == phase_name]
        pb = int(ps["is_ball_faced"].sum())
        if pb == 0:
            continue
        pr = int(ps["Batsman_Scored"].sum())
        phases.append(
            {
                "phase": phase_name,
                "balls": pb,
                "runs": pr,
                "strike_rate": round(pr * 100.0 / pb, 1),
                "dismissals": int(ps["is_dismissal"].sum()),
            }
        )

    return {
        "batter": batter_name,
        "bowler": bowler_name,
        "balls": balls,
        "runs": runs,
        "strike_rate": round(runs * 100.0 / balls, 1) if balls > 0 else 0.0,
        "dismissals": dismissals,
        "fours": fours,
        "sixes": sixes,
        "dot_pct": round(dots * 100.0 / balls, 1) if balls > 0 else 0.0,
        "phases": phases,
    }


def find_similar_players(
    player_name: str,
    role: str = "batsman",
    top_n: int = 5,
    df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Find top-N statistically similar IPL players using standardized cosine similarity."""
    if role == "batsman":
        if df is None:
            df = pd.read_csv(BATSMEN_CLUSTERS_PATH)
        features = list(BATSMEN_CLUSTER_FEATURES) + ["Dot_Ball_Pct"]
    elif role == "bowler":
        if df is None:
            df = pd.read_csv(BOWLERS_CLUSTERS_PATH)
        features = list(BOWLERS_CLUSTER_FEATURES)
    else:
        raise ValueError("role must be 'batsman' or 'bowler'.")

    matches = df[df["Player_Name"] == player_name]
    if matches.empty:
        raise ValueError(f"Player {player_name!r} not found in qualified {role}s.")

    target_idx = int(matches.index[0])
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[features])
    sims = cosine_similarity(x_scaled[target_idx : target_idx + 1], x_scaled)[0]

    order = np.argsort(-sims)
    neighbors: list[dict[str, Any]] = []
    for idx in order:
        if int(idx) == target_idx:
            continue
        row = df.iloc[int(idx)]
        neighbors.append(
            {
                "player_name": str(row["Player_Name"]),
                "country": str(row["Country"]),
                "archetype": str(row["archetype"]),
                "similarity_pct": round(float(sims[int(idx)]) * 100.0, 1),
            }
        )
        if len(neighbors) >= top_n:
            break
    return neighbors


def run_all_ipl_insights(save_artifacts: bool = True) -> dict[str, Any]:
    """Generate phase splits, partnerships, fielding, venues, seasons, GMM, roles & Dream XI."""
    ensure_output_dirs()
    if not (BATSMEN_CLUSTERS_PATH.exists() and BOWLERS_CLUSTERS_PATH.exists()):
        raise FileNotFoundError("Run `cricket-analytics cluster` before `insights`.")

    bbb, players = load_and_clean_ipl_data()
    batsmen = pd.read_csv(BATSMEN_CLUSTERS_PATH)
    bowlers = pd.read_csv(BOWLERS_CLUSTERS_PATH)
    all_rounders = pd.read_csv(ALL_ROUNDERS_PATH)

    bat_phase, bowl_phase = compute_phase_stats(bbb, players)
    partnerships, fielding = compute_partnerships_and_fielding(bbb, players)
    venues, seasons, h2h = compute_venue_season_team_stats(bbb, players)
    gmm_bat, gmm_bowl = compute_gmm_soft_profiles(batsmen, bowlers)
    roles_df = build_player_roles_table(batsmen, bowlers, all_rounders)
    dream_xi = optimize_dream_xi(roles_df)

    summary = {
        "bat_phase_rows": int(len(bat_phase)),
        "bowl_phase_rows": int(len(bowl_phase)),
        "partnerships_saved": int(len(partnerships)),
        "fielding_rows": int(len(fielding)),
        "venues_analyzed": int(len(venues)),
        "seasons_analyzed": int(len(seasons)),
        "gmm_batters": int(len(gmm_bat)),
        "gmm_bowlers": int(len(gmm_bowl)),
        "dream_xi_players": dream_xi["Player_Name"].tolist(),
        "dream_xi_credits_used": round(float(dream_xi["Credits"].sum()), 1),
        "dream_xi_overseas": int(dream_xi["Is_Overseas"].sum()),
    }

    if save_artifacts:
        bat_phase.to_csv(IPL_PHASE_BATTERS_PATH, index=False)
        bowl_phase.to_csv(IPL_PHASE_BOWLERS_PATH, index=False)
        partnerships.to_csv(IPL_PARTNERSHIPS_PATH, index=False)
        fielding.to_csv(IPL_FIELDING_PATH, index=False)
        venues.to_csv(IPL_VENUE_STATS_PATH, index=False)
        seasons.to_csv(IPL_SEASON_TRENDS_PATH, index=False)
        h2h.to_csv(IPL_TEAM_H2H_PATH, index=False)
        gmm_bat.to_csv(IPL_GMM_BATTERS_PATH, index=False)
        gmm_bowl.to_csv(IPL_GMM_BOWLERS_PATH, index=False)
        roles_df.to_csv(IPL_PLAYER_ROLES_PATH, index=False)
        dream_xi.to_csv(IPL_DREAM_XI_PATH, index=False)
        IPL_INSIGHTS_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
