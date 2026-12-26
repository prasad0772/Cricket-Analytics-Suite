"""Unit tests for cricket-rule-compliant IPL statistics and scaled clustering."""

from __future__ import annotations

import pandas as pd

from cricket_analytics.player_clustering import (
    compute_batsmen_stats,
    compute_bowlers_stats,
    evaluate_k_range,
)


def test_cricket_extras_and_dismissal_rules() -> None:
    players = pd.DataFrame(
        [
            {
                "Player_Id": 1,
                "Player_Name": "Batter One",
                "Batting_Hand": "Right_Hand",
                "Bowling_Skill": "Right-arm medium",
                "DOB": "1-Jan-90",
                "Country": "India",
            },
            {
                "Player_Id": 2,
                "Player_Name": "Bowler One",
                "Batting_Hand": "Right_Hand",
                "Bowling_Skill": "Right-arm fast",
                "DOB": "2-Jan-90",
                "Country": "Australia",
            },
        ]
    )

    # Synthetic 1 over + extras:
    # - Ball 1: 4 runs off bat (legal, dot=0, boundary=1)
    # - Ball 2: wide + 1 extra (NOT ball faced, NOT legal ball, +1 bowler run)
    # - Ball 3: noball + 1 extra + 2 bat runs (ball faced=1, NOT legal ball, +3 bowler runs)
    # - Ball 4: legbye + 4 extra (ball faced=1, legal ball=1, 0 bowler runs, dot for batter & bowler)
    # - Ball 5: bye + 1 extra (ball faced=1, legal ball=1, 0 bowler runs)
    # - Ball 6: caught (ball faced=1, legal ball=1, batter dismissed=1, bowler wicket=1)
    # - Ball 7: run out (ball faced=1, legal ball=1, batter dismissed=1, bowler wicket=0)
    # - Ball 8: retired hurt (ball faced=1, legal ball=1, batter dismissed=0, bowler wicket=0)
    bbb = pd.DataFrame(
        [
            {
                "Match_Id": 100,
                "Innings_Id": 1,
                "Striker_Id": 1,
                "Bowler_Id": 2,
                "Batsman_Scored": 4,
                "Extra_Type": "",
                "Extra_Runs": 0,
                "Player_dissimal_Id": None,
                "Dissimal_Type": "",
            },
            {
                "Match_Id": 100,
                "Innings_Id": 1,
                "Striker_Id": 1,
                "Bowler_Id": 2,
                "Batsman_Scored": 0,
                "Extra_Type": "wides",
                "Extra_Runs": 1,
                "Player_dissimal_Id": None,
                "Dissimal_Type": "",
            },
            {
                "Match_Id": 100,
                "Innings_Id": 1,
                "Striker_Id": 1,
                "Bowler_Id": 2,
                "Batsman_Scored": 2,
                "Extra_Type": "noballs",
                "Extra_Runs": 1,
                "Player_dissimal_Id": None,
                "Dissimal_Type": "",
            },
            {
                "Match_Id": 100,
                "Innings_Id": 1,
                "Striker_Id": 1,
                "Bowler_Id": 2,
                "Batsman_Scored": 0,
                "Extra_Type": "legbyes",
                "Extra_Runs": 4,
                "Player_dissimal_Id": None,
                "Dissimal_Type": "",
            },
            {
                "Match_Id": 100,
                "Innings_Id": 1,
                "Striker_Id": 1,
                "Bowler_Id": 2,
                "Batsman_Scored": 0,
                "Extra_Type": "byes",
                "Extra_Runs": 1,
                "Player_dissimal_Id": None,
                "Dissimal_Type": "",
            },
            {
                "Match_Id": 100,
                "Innings_Id": 1,
                "Striker_Id": 1,
                "Bowler_Id": 2,
                "Batsman_Scored": 0,
                "Extra_Type": "",
                "Extra_Runs": 0,
                "Player_dissimal_Id": 1.0,
                "Dissimal_Type": "caught",
            },
            {
                "Match_Id": 100,
                "Innings_Id": 1,
                "Striker_Id": 1,
                "Bowler_Id": 2,
                "Batsman_Scored": 0,
                "Extra_Type": "",
                "Extra_Runs": 0,
                "Player_dissimal_Id": 1.0,
                "Dissimal_Type": "run out",
            },
            {
                "Match_Id": 100,
                "Innings_Id": 1,
                "Striker_Id": 1,
                "Bowler_Id": 2,
                "Batsman_Scored": 0,
                "Extra_Type": "",
                "Extra_Runs": 0,
                "Player_dissimal_Id": 1.0,
                "Dissimal_Type": "retired hurt",
            },
        ]
    )

    bat = compute_batsmen_stats(bbb, players, min_balls=1)
    assert len(bat) == 1
    row_bat = bat.iloc[0]
    assert row_bat["Runs"] == 6
    assert row_bat["Balls_Faced"] == 7  # excludes wide, keeps noball
    assert row_bat["Dismissals"] == 2  # excludes retired hurt
    assert row_bat["Fours"] == 1
    assert row_bat["Sixes"] == 0

    bowl = compute_bowlers_stats(bbb, players, min_overs=1)
    assert len(bowl) == 1
    row_bowl = bowl.iloc[0]
    assert row_bowl["Legal_Balls"] == 6  # excludes wide & noball
    assert row_bowl["Runs_Conceded"] == 8  # 4 + 1 (wide) + 2 + 1 (noball); excludes byes/legbyes
    assert row_bowl["Wickets"] == 1  # caught only; excludes run out & retired hurt
    assert row_bowl["Econ_Rate"] == 8.0


def test_evaluate_k_range_scales_features() -> None:
    # Feature A spans thousands; Feature B spans 0..1. After scaling, both have std ~ 1.
    df = pd.DataFrame(
        {
            "A": [1000, 1050, 2000, 2050, 3000, 3050, 4000, 4050],
            "B": [0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9],
        }
    )
    scores, _, x_scaled = evaluate_k_range(df, ("A", "B"), k_range=range(2, 5))
    assert len(scores) == 3
    assert abs(x_scaled[:, 0].std() - 1.0) < 1e-6
    assert abs(x_scaled[:, 1].std() - 1.0) < 1e-6
