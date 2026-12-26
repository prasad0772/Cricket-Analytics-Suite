"""Safe offline/ZIP ingestion pipeline converting Cricsheet JSON feeds to IPL-schema CSVs.

Supports modern Cricsheet match archives (https://cricsheet.org/downloads/ipl_json.zip)
without requiring internet access during tests or CI. Includes strict ZIP-slip protection.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

ALLOWED_CRICSHEET_HOSTS: frozenset[str] = frozenset({"cricsheet.org"})


def parse_cricsheet_match_json(
    payload: dict[str, Any],
    match_id: int,
    player_id_map: dict[str, int],
    team_id_map: dict[str, int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert one Cricsheet JSON match dictionary into normalized Match + Ball_by_Ball rows."""
    info = payload.get("info", {})
    teams = info.get("teams", [])
    if len(teams) != 2:
        raise ValueError(f"Expected 2 teams in match {match_id}, got {teams!r}.")

    for team_name in teams:
        if team_name not in team_id_map:
            team_id_map[team_name] = len(team_id_map) + 1

    outcome = info.get("outcome", {})
    winner_name = outcome.get("winner")
    win_by = outcome.get("by", {})
    win_type = "by runs" if "runs" in win_by else "by wickets" if "wickets" in win_by else ""
    won_by = int(win_by.get("runs", win_by.get("wickets", 0))) if win_type else 0
    toss = info.get("toss", {})
    toss_winner = toss.get("winner", teams[0])
    dates = info.get("dates", [""])
    season = str(info.get("season", ""))

    match_row: dict[str, Any] = {
        "Match_Id": match_id,
        "Match_Date": dates[0],
        "Team_Name_Id": team_id_map[teams[0]],
        "Opponent_Team_Id": team_id_map[teams[1]],
        "Season_Id": season,
        "Venue_Name": info.get("venue", ""),
        "Toss_Winner_Id": team_id_map.get(toss_winner, team_id_map[teams[0]]),
        "Toss_Decision": toss.get("decision", "bat"),
        "IS_Superover": 1 if outcome.get("eliminator") else 0,
        "IS_Result": 1 if winner_name else 0,
        "Is_DuckWorthLewis": 1 if outcome.get("method") == "D/L" else 0,
        "Win_Type": win_type,
        "Won_By": won_by,
        "Match_Winner_Id": team_id_map.get(winner_name) if winner_name else None,
        "City_Name": info.get("city", ""),
        "Host_Country": "India",
    }

    ball_rows: list[dict[str, Any]] = []
    for innings_idx, innings_obj in enumerate(payload.get("innings", []), start=1):
        batting_team = innings_obj.get("team", teams[0])
        bowling_team = teams[1] if batting_team == teams[0] else teams[0]
        bat_id = team_id_map[batting_team]
        bowl_id = team_id_map[bowling_team]

        for over_obj in innings_obj.get("overs", []):
            over_num = int(over_obj.get("over", 0)) + 1
            for ball_idx, delivery in enumerate(over_obj.get("deliveries", []), start=1):
                for p_key in ("batter", "non_striker", "bowler"):
                    pname = delivery.get(p_key, "")
                    if pname and pname not in player_id_map:
                        player_id_map[pname] = len(player_id_map) + 1

                runs = delivery.get("runs", {})
                extras = delivery.get("extras", {})
                extra_type = next(iter(extras.keys()), "")
                extra_runs = int(sum(extras.values())) if extras else 0

                wickets = delivery.get("wickets", [])
                dismissal_type = ""
                dismissed_id = None
                fielder_id = None
                if wickets:
                    w = wickets[0]
                    dismissal_type = str(w.get("kind", ""))
                    p_out = w.get("player_out", "")
                    if p_out:
                        if p_out not in player_id_map:
                            player_id_map[p_out] = len(player_id_map) + 1
                        dismissed_id = player_id_map[p_out]
                    fielders = w.get("fielders", [])
                    if fielders and fielders[0].get("name"):
                        fname = fielders[0]["name"]
                        if fname not in player_id_map:
                            player_id_map[fname] = len(player_id_map) + 1
                        fielder_id = player_id_map[fname]

                ball_rows.append(
                    {
                        "Match_Id": match_id,
                        "Innings_Id": innings_idx,
                        "Over_Id": over_num,
                        "Ball_Id": ball_idx,
                        "Team_Batting_Id": bat_id,
                        "Team_Bowling_Id": bowl_id,
                        "Striker_Id": player_id_map.get(delivery.get("batter", "")),
                        "Striker_Batting_Position": 0,
                        "Non_Striker_Id": player_id_map.get(delivery.get("non_striker", "")),
                        "Bowler_Id": player_id_map.get(delivery.get("bowler", "")),
                        "Batsman_Scored": int(runs.get("batter", 0)),
                        "Extra_Type": extra_type,
                        "Extra_Runs": extra_runs,
                        "Player_dissimal_Id": dismissed_id,
                        "Dissimal_Type": dismissal_type,
                        "Fielder_Id": fielder_id,
                    }
                )
    return match_row, ball_rows


def ingest_cricsheet_zip(
    zip_path: Path,
    output_dir: Path,
    *,
    max_matches: int | None = None,
) -> dict[str, int]:
    """Safely parse a local Cricsheet JSON ZIP archive into normalized CSV files."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Cricsheet zip not found: {zip_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    matches: list[dict[str, Any]] = []
    balls: list[dict[str, Any]] = []
    player_id_map: dict[str, int] = {}
    team_id_map: dict[str, int] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        json_names = sorted(n for n in zf.namelist() if n.endswith(".json"))
        if max_matches is not None:
            json_names = json_names[:max_matches]

        for idx, member in enumerate(json_names, start=1):
            # Strict ZIP-slip defense: disallow path traversal or absolute names
            member_path = Path(member)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe zip member path rejected: {member!r}")
            with zf.open(member) as handle:
                payload = json.load(handle)
            stem = member_path.stem
            match_id = int(stem) if stem.isdigit() else idx
            m_row, b_rows = parse_cricsheet_match_json(
                payload, match_id, player_id_map, team_id_map
            )
            matches.append(m_row)
            balls.extend(b_rows)

    pd.DataFrame(matches).to_csv(output_dir / "Match.csv", index=False)
    pd.DataFrame(balls).to_csv(output_dir / "Ball_by_Ball.csv", index=False)
    pd.DataFrame(
        [
            {"Player_Id": pid, "Player_Name": name}
            for name, pid in sorted(player_id_map.items(), key=lambda x: x[1])
        ]
    ).to_csv(output_dir / "Player.csv", index=False)
    pd.DataFrame(
        [
            {"Team_Id": tid, "Team_Name": name}
            for name, tid in sorted(team_id_map.items(), key=lambda x: x[1])
        ]
    ).to_csv(output_dir / "Team.csv", index=False)

    return {
        "matches": len(matches),
        "deliveries": len(balls),
        "players": len(player_id_map),
        "teams": len(team_id_map),
    }
