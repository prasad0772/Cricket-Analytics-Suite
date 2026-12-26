"""Comprehensive Cricket Analytics Dashboard by K Omkar Prasad."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cricket_analytics.config import (  # noqa: E402
    ALL_ROUNDERS_PATH,
    BATSMEN_CLUSTERS_PATH,
    BOWLERS_CLUSTERS_PATH,
    FEATURE_AUDIT_PATH,
    IPL_FIELDING_PATH,
    IPL_GMM_BATTERS_PATH,
    IPL_GMM_BOWLERS_PATH,
    IPL_PARTNERSHIPS_PATH,
    IPL_PHASE_BATTERS_PATH,
    IPL_PHASE_BOWLERS_PATH,
    IPL_PLAYER_ROLES_PATH,
    IPL_SEASON_TRENDS_PATH,
    IPL_TEAM_H2H_PATH,
    IPL_VENUE_STATS_PATH,
    IPL_WIN_PROB_REPLAYS_PATH,
    ODI_CLUSTERS_PATH,
    ODI_METRICS_PATH,
    OPTUNA_TUNING_PATH,
    SCORE_METRICS_PATH,
    T20I_REPLAYS_PATH,
    T20I_TEAMS,
    VALIDATION_REPORT_PATH,
    WIN_PROB_METRICS_PATH,
)
from cricket_analytics.ipl_insights import (  # noqa: E402
    find_similar_players,
    get_head_to_head_matchup,
    optimize_dream_xi,
)
from cricket_analytics.player_clustering import load_and_clean_ipl_data  # noqa: E402
from cricket_analytics.score_prediction import (  # noqa: E402
    load_quantile_models,
    load_score_model,
    predict_score_with_explanation,
)
from cricket_analytics.win_probability import (  # noqa: E402
    load_win_prob_model,
    predict_win_probability,
)

TEAM_CODES: dict[str, str] = {
    "Australia": "AUS",
    "Bangladesh": "BAN",
    "England": "ENG",
    "India": "IND",
    "New Zealand": "NZ",
    "Pakistan": "PAK",
    "South Africa": "SA",
    "Sri Lanka": "SL",
    "West Indies": "WI",
}

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0B1220",
        "sidebar_bg": "#0F172A",
        "card_bg": "#131D31",
        "sub_bg": "#1A2742",
        "border": "rgba(148, 163, 184, 0.20)",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "accent": "#38BDF8",
        "accent_soft": "rgba(56, 189, 248, 0.14)",
        "amber": "#FBBF24",
        "amber_soft": "rgba(251, 191, 36, 0.14)",
        "teal": "#2DD4BF",
        "red": "#F87171",
        "hero_bg": "linear-gradient(125deg, #10203B 0%, #122949 55%, #0D3347 100%)",
        "score_card_bg": "linear-gradient(160deg, #162642 0%, #101B30 100%)",
        "shadow": "0 8px 24px rgba(0, 0, 0, 0.28)",
        "plot_template": "plotly_dark",
        "plot_paper": "#131D31",
        "plot_grid": "rgba(148, 163, 184, 0.14)",
        "plot_font": "#E2E8F0",
        "range_fill": "rgba(56, 189, 248, 0.28)",
        "curr_bar": "rgba(45, 212, 191, 0.72)",
        "crr_marker": "#FBBF24",
        "input_bg": "#0F172A",
    },
    "light": {
        "bg": "#F4F7FB",
        "sidebar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "sub_bg": "#F1F5F9",
        "border": "#DCE3EE",
        "text": "#0F172A",
        "muted": "#475569",
        "accent": "#0284C7",
        "accent_soft": "rgba(2, 132, 199, 0.10)",
        "amber": "#D97706",
        "amber_soft": "rgba(217, 119, 6, 0.10)",
        "teal": "#0D9488",
        "red": "#DC2626",
        "hero_bg": "linear-gradient(125deg, #FFFFFF 0%, #F0F9FF 60%, #E0F2FE 100%)",
        "score_card_bg": "linear-gradient(160deg, #FFFFFF 0%, #F0F9FF 100%)",
        "shadow": "0 6px 20px rgba(15, 23, 42, 0.06)",
        "plot_template": "plotly_white",
        "plot_paper": "#FFFFFF",
        "plot_grid": "rgba(15, 23, 42, 0.08)",
        "plot_font": "#0F172A",
        "range_fill": "rgba(2, 132, 199, 0.22)",
        "curr_bar": "rgba(13, 148, 136, 0.72)",
        "crr_marker": "#D97706",
        "input_bg": "#F8FAFC",
    },
}

PLOT_COLORS_BY_THEME: dict[str, list[str]] = {
    "dark": ["#38BDF8", "#FB923C", "#2DD4BF", "#FBBF24", "#A78BFA", "#F472B6"],
    "light": ["#0284C7", "#EA580C", "#0D9488", "#CA8A04", "#7C3AED", "#DB2777"],
}

ARCHETYPE_DESCRIPTIONS: dict[str, str] = {
    "Elite Volume Scorers": "High career runs with consistent scoring rate and strong longevity.",
    "Consistent Anchors": "Steady accumulators who stabilize the innings and rotate strike.",
    "Aggressive Power Hitters": "High strike rates and frequent boundaries, ideal finishers.",
    "Developing / Support Batters": "Lower-volume batters or bowling-leaning contributors.",
    "Workhorse Wicket-Takers": "High overs bowled and leading wicket counts across seasons.",
    "Economical Restrictors": "Tight economy rates and high dot-ball pressure.",
    "Balanced Support Bowlers": "Reliable all-round bowling options through the middle overs.",
    "High-Variance / Death Options": "Higher economy rates, often bowling tough death overs.",
}

st.set_page_config(
    page_title="Cricket Analytics",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _build_css(t: dict[str, str]) -> str:
    return f"""
<style>
.stAppDeployButton, .stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stDeployButton"] {{
    display: none !important;
    visibility: hidden !important;
}}
.stApp, [data-testid="stAppViewContainer"] {{
    background-color: {t["bg"]} !important;
    color: {t["text"]} !important;
}}
[data-testid="stHeader"] {{ background-color: transparent !important; }}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {{
    background-color: {t["sidebar_bg"]} !important;
    border-right: 1px solid {t["border"]} !important;
}}
.block-container {{ padding-top: 1.35rem; padding-bottom: 2.5rem; max-width: 1320px; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp p, .stApp li, .stApp span, .stApp label,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] li, [data-testid="stSidebar"] label {{
    color: {t["text"]};
}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {t["muted"]} !important; }}
[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: {t["card_bg"]} !important;
    border: 1px solid {t["border"]} !important;
    border-radius: 14px !important;
    box-shadow: {t["shadow"]};
}}
[data-baseweb="select"] > div, [data-baseweb="input"] > div,
[data-baseweb="base-input"] > input, .stNumberInput input, .stTextInput input {{
    background-color: {t["input_bg"]} !important;
    color: {t["text"]} !important;
    border-color: {t["border"]} !important;
    border-radius: 10px !important;
}}
[data-baseweb="popover"], [data-baseweb="popover"] ul, [data-baseweb="menu"] {{
    background-color: {t["card_bg"]} !important;
    color: {t["text"]} !important;
    border: 1px solid {t["border"]} !important;
}}
[data-baseweb="menu"] li {{ color: {t["text"]} !important; }}
[data-baseweb="menu"] li:hover {{ background-color: {t["accent_soft"]} !important; }}
[data-baseweb="tag"] {{
    background-color: {t["accent_soft"]} !important;
    color: {t["accent"]} !important;
    border: 1px solid {t["border"]} !important;
}}
[data-testid="stExpander"] details {{
    background-color: {t["card_bg"]} !important;
    border: 1px solid {t["border"]} !important;
    border-radius: 12px !important;
}}
[data-testid="stExpander"] summary {{ color: {t["text"]} !important; font-weight: 600 !important; }}
.stRadio > div[role="radiogroup"] label {{
    background-color: {t["card_bg"]};
    border: 1px solid {t["border"]};
    border-radius: 999px;
    padding: 0.25rem 0.78rem;
    margin-right: 0.22rem;
}}
div[data-baseweb="tab-list"] {{ gap: 0.4rem; border-bottom: 1px solid {t["border"]}; margin-bottom: 0.75rem; }}
button[data-baseweb="tab"] {{
    border-radius: 10px 10px 0 0 !important;
    padding: 0.55rem 0.95rem !important;
    font-weight: 600 !important;
    background-color: transparent !important;
    color: {t["muted"]} !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: {t["accent"]} !important;
    background-color: {t["accent_soft"]} !important;
}}
div[data-testid="stMetric"] {{
    background-color: {t["card_bg"]} !important;
    border: 1px solid {t["border"]} !important;
    border-radius: 12px !important;
    padding: 0.75rem 0.95rem !important;
    box-shadow: {t["shadow"]};
}}
div[data-testid="stMetric"] label, div[data-testid="stMetric"] label p {{ color: {t["muted"]} !important; font-size: 0.80rem !important; font-weight: 600 !important; }}
div[data-testid="stMetricValue"] {{ color: {t["text"]} !important; }}
.header-card {{
    background: {t["hero_bg"]};
    border: 1px solid {t["border"]};
    border-radius: 16px;
    padding: 1.25rem 1.6rem;
    margin-bottom: 1.0rem;
    box-shadow: {t["shadow"]};
}}
.header-title {{ font-size: 1.9rem; font-weight: 800; letter-spacing: -0.02em; margin: 0 0 0.25rem 0; color: {t["text"]}; }}
.header-sub {{ font-size: 0.96rem; color: {t["muted"]}; margin: 0; line-height: 1.48; }}
.pred-card {{
    background: {t["score_card_bg"]};
    border: 1px solid {t["accent"]};
    border-radius: 16px;
    padding: 1.25rem 1.35rem;
    text-align: center;
    box-shadow: {t["shadow"]};
    margin-bottom: 0.8rem;
}}
.pred-matchup {{ text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.75rem; color: {t["muted"]}; font-weight: 700; }}
.pred-score {{ font-size: 3.2rem; font-weight: 800; line-height: 1.05; color: {t["accent"]}; margin: 0.2rem 0 0.3rem 0; }}
.pred-summary {{ font-size: 0.92rem; color: {t["text"]}; line-height: 1.45; }}
.pred-chip {{
    display: inline-block; margin-top: 0.6rem; padding: 0.2rem 0.7rem;
    border-radius: 999px; font-size: 0.75rem; font-weight: 600;
    background: {t["amber_soft"]}; color: {t["amber"]}; border: 1px solid {t["border"]};
}}
.squad-card {{
    background: {t["card_bg"]}; border: 1px solid {t["border"]}; border-left: 4px solid {t["accent"]};
    border-radius: 10px; padding: 0.68rem 0.88rem; margin-bottom: 0.5rem; box-shadow: {t["shadow"]};
}}
.squad-card-ar {{ border-left-color: {t["amber"]}; }}
.squad-card-bowl {{ border-left-color: {t["teal"]}; }}
.squad-name {{ font-weight: 700; font-size: 0.94rem; color: {t["text"]}; }}
.squad-meta {{ font-size: 0.79rem; color: {t["muted"]}; margin-top: 0.14rem; }}
.spotlight-card {{
    background: {t["sub_bg"]}; border: 1px solid {t["border"]}; border-radius: 12px;
    padding: 0.9rem 1.05rem; margin-top: 0.35rem;
}}
.spotlight-role {{
    display: inline-block; padding: 0.16rem 0.6rem; border-radius: 999px; font-size: 0.74rem;
    font-weight: 600; background: {t["accent_soft"]}; color: {t["accent"]}; margin-right: 0.3rem; margin-bottom: 0.3rem;
}}
.section-hint {{ font-size: 0.86rem; color: {t["muted"]}; margin-top: -0.35rem; margin-bottom: 0.65rem; }}
hr {{ border-color: {t["border"]} !important; }}
</style>
"""


@st.cache_resource
def _cached_score_bundle():
    return load_score_model(), load_quantile_models()


@st.cache_resource
def _cached_wp_bundle():
    return load_win_prob_model()


@st.cache_data
def _cached_ipl_raw():
    return load_and_clean_ipl_data()


@st.cache_data
def _load_json(path_str: str) -> Any:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data
def _load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def _style_plotly(fig: go.Figure, t: dict[str, str], *, height: int = 390) -> go.Figure:
    fig.update_layout(
        template=t["plot_template"],
        height=height,
        paper_bgcolor=t["plot_paper"],
        plot_bgcolor=t["plot_paper"],
        margin={"l": 20, "r": 20, "t": 48, "b": 25},
        font={"color": t["plot_font"], "family": "sans-serif"},
        legend={"bgcolor": "rgba(0,0,0,0)", "borderwidth": 0},
        xaxis={"gridcolor": t["plot_grid"]},
        yaxis={"gridcolor": t["plot_grid"]},
    )
    return fig


def _build_forecast_chart(
    curr: int, pred: int, lo: int, hi: int, pace: float, t: dict[str, str]
) -> go.Figure:
    axis_max = max(240, int(max(hi, pace, pred) * 1.12))
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=["Score"],
            x=[max(1, hi - lo)],
            base=[lo],
            orientation="h",
            name="Dynamic 80% Range",
            marker={"color": t["range_fill"], "line": {"color": t["accent"], "width": 1.5}},
            hovertemplate=f"Likely finish: {lo}–{hi} runs<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=["Score"],
            x=[curr],
            orientation="h",
            name="Current Score",
            marker={"color": t["curr_bar"]},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[pace],
            y=["Score"],
            mode="markers+text",
            name="Run-Rate Pace",
            text=[f"Pace {pace:.0f}"],
            textposition="bottom center",
            marker={"color": t["crr_marker"], "size": 13, "symbol": "diamond"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[pred],
            y=["Score"],
            mode="markers+text",
            name="Forecast",
            text=[f"Forecast {pred}"],
            textposition="top center",
            marker={"color": t["accent"], "size": 16},
        )
    )
    fig.update_layout(
        barmode="overlay",
        xaxis={"range": [0, axis_max], "title": "Runs"},
        yaxis={"showticklabels": False},
        title="How the Forecast Compares",
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.52, "x": 0},
    )
    return _style_plotly(fig, t, height=235)


def _clear_score_inputs() -> None:
    for key in (
        "pred_batting_team",
        "pred_bowling_team",
        "pred_completed_ov",
        "pred_ball_in_ov",
        "pred_current_score",
        "pred_wickets_lost",
        "pred_prev_30_runs",
        "pred_prev_30_wickets",
        "pred_prev_30_dots",
        "pred_prev_30_boundaries",
    ):
        st.session_state[key] = None


# ---------------- SIDEBAR ----------------
st.session_state.setdefault("theme_mode", "Dark")
with st.sidebar:
    st.markdown("### 🏏 Cricket Analytics")
    st.caption("Live forecasts, match probabilities, matchups, scouting & Dream XI builder.")
    st.divider()
    st.markdown("**Appearance**")
    selected_theme = st.radio(
        "Theme",
        options=["Dark", "Light"],
        horizontal=True,
        key="theme_mode",
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Inside This App**")
    st.markdown(
        "- **Score Predictor:** live 1st-innings forecast, explanation & replay worm\n"
        "- **Chase Win %:** 2nd-innings win probability & IPL thriller replays\n"
        "- **IPL Players:** search, phase splits, radar compare, soft roles & similar players\n"
        "- **Matchups & XI:** batter-vs-bowler, partnerships, fielding & Dream XI optimizer\n"
        "- **Venues & Seasons:** stadium trends, toss impact & head-to-head matrix\n"
        "- **ODI & Data:** career batting groups & cleaning summary"
    )
    st.divider()
    st.caption("Built by **K Omkar Prasad**")

theme_key = "dark" if selected_theme == "Dark" else "light"
theme = THEMES[theme_key]
colors = PLOT_COLORS_BY_THEME[theme_key]
st.markdown(_build_css(theme), unsafe_allow_html=True)

st.markdown(
    """
    <div class="header-card">
        <div class="header-title">🏏 Cricket Analytics</div>
        <p class="header-sub">
            Forecast T20 scores with explanation charts, simulate IPL chases, scout player matchups,
            build constraint-valid Dream XIs, and explore stadium & season insights.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_score, tab_wp, tab_players, tab_matchups, tab_venues, tab_odi = st.tabs(
    [
        "🎯 Score Predictor",
        "🔥 Chase Win %",
        "📊 IPL Players",
        "⚔️ Matchups & XI",
        "🏟️ Venues & Seasons",
        "🌍 ODI & Data",
    ]
)

# =====================================================================
# TAB 1: SCORE PREDICTOR + SHAP + REPLAY WORM
# =====================================================================
with tab_score:
    try:
        score_model, score_meta = _cached_score_bundle()[0]
        quantile_models = _cached_score_bundle()[1]
        score_metrics = _load_json(str(SCORE_METRICS_PATH))
    except FileNotFoundError as exc:
        st.error(str(exc))
    else:
        left_col, right_col = st.columns([1.4, 1.15], gap="large")
        with left_col, st.container(border=True):
            st.markdown("##### 1. Teams & Overs")
            c1, c2 = st.columns(2)
            with c1:
                bat_tm = st.selectbox(
                    "Batting Team",
                    T20I_TEAMS,
                    index=None,
                    placeholder="Select batting team",
                    key="pred_batting_team",
                )
            with c2:
                bowl_opts = (
                    [tm for tm in T20I_TEAMS if tm != bat_tm] if bat_tm else list(T20I_TEAMS)
                )
                if st.session_state.get("pred_bowling_team") == bat_tm:
                    st.session_state["pred_bowling_team"] = None
                bowl_tm = st.selectbox(
                    "Bowling Team",
                    bowl_opts,
                    index=None,
                    placeholder="Select bowling team",
                    key="pred_bowling_team",
                )
            o1, o2 = st.columns(2)
            with o1:
                comp_ov = st.number_input(
                    "Completed Overs (5–19)",
                    min_value=5,
                    max_value=19,
                    value=None,
                    step=1,
                    placeholder="e.g. 10",
                    key="pred_completed_ov",
                )
            with o2:
                ball_ov = st.number_input(
                    "Balls in Over (0–5)",
                    min_value=0,
                    max_value=5,
                    value=None,
                    step=1,
                    placeholder="e.g. 3",
                    key="pred_ball_in_ov",
                )

            st.divider()
            st.markdown("##### 2. Current Scoreboard")
            s1, s2 = st.columns(2)
            with s1:
                curr_score = st.number_input(
                    "Current Runs",
                    min_value=0,
                    max_value=300,
                    value=None,
                    step=1,
                    placeholder="e.g. 78",
                    key="pred_current_score",
                )
            with s2:
                wkts = st.number_input(
                    "Wickets Lost (0–10)",
                    min_value=0,
                    max_value=10,
                    value=None,
                    step=1,
                    placeholder="e.g. 2",
                    key="pred_wickets_lost",
                )

            st.divider()
            st.markdown("##### 3. Recent Form (Last 5 Overs)")
            r1, r2 = st.columns(2)
            with r1:
                p30_runs = st.number_input(
                    "Runs Scored",
                    min_value=0,
                    max_value=max(0, int(curr_score)) if curr_score is not None else 300,
                    value=None,
                    step=1,
                    placeholder="e.g. 40",
                    key="pred_prev_30_runs",
                )
            with r2:
                p30_wkts = st.number_input(
                    "Wickets Lost (Last 5 ov)",
                    min_value=0,
                    max_value=max(0, int(wkts)) if wkts is not None else 10,
                    value=None,
                    step=1,
                    placeholder="e.g. 1",
                    key="pred_prev_30_wickets",
                )
            r3, r4 = st.columns(2)
            with r3:
                p30_dots = st.number_input(
                    "Dot Balls (0–30)",
                    min_value=0,
                    max_value=30,
                    value=None,
                    step=1,
                    placeholder="e.g. 9",
                    key="pred_prev_30_dots",
                )
            with r4:
                max_b = 30 - int(p30_dots) if p30_dots is not None else 30
                p30_bounds = st.number_input(
                    "Boundaries (4s + 6s)",
                    min_value=0,
                    max_value=max_b,
                    value=None,
                    step=1,
                    placeholder="e.g. 5",
                    key="pred_prev_30_boundaries",
                )

            st.button("Clear Inputs", on_click=_clear_score_inputs)

        required_fields = {
            "Batting Team": bat_tm,
            "Bowling Team": bowl_tm,
            "Completed Overs": comp_ov,
            "Balls in Over": ball_ov,
            "Current Runs": curr_score,
            "Wickets Lost": wkts,
            "Runs Scored (Last 5 ov)": p30_runs,
            "Wickets Lost (Last 5 ov)": p30_wkts,
            "Dot Balls": p30_dots,
            "Boundaries": p30_bounds,
        }
        missing = [label for label, val in required_fields.items() if val is None]

        with right_col:
            if missing:
                missing_text = html.escape(", ".join(missing))
                st.markdown(
                    f'<div class="pred-card">'
                    f'<div class="pred-matchup">Custom Match Forecast</div>'
                    f'<div class="pred-score" style="font-size:2.0rem;margin:0.8rem 0;">—</div>'
                    f'<div class="pred-summary">Fill in your match details on the left to generate a live forecast and explanation.</div>'
                    f'<div class="squad-meta" style="margin-top:0.7rem;">Remaining: {missing_text}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                overs_val = float(f"{int(comp_ov)}.{int(ball_ov)}")
                try:
                    res, expl = predict_score_with_explanation(
                        str(bat_tm),
                        str(bowl_tm),
                        overs_val,
                        int(curr_score),
                        int(wkts),
                        int(p30_runs),
                        int(p30_wkts),
                        int(p30_dots),
                        int(p30_bounds),
                        model=score_model,
                        metadata=score_meta,
                        quantile_models=quantile_models,
                    )
                except ValueError as err:
                    st.warning(str(err))
                else:
                    delta = res.predicted_score - round(res.projected_crr)
                    pace_word = "above" if delta >= 0 else "below"
                    tag = html.escape(
                        f"{TEAM_CODES.get(res.batting_team, res.batting_team)} vs "
                        f"{TEAM_CODES.get(res.bowling_team, res.bowling_team)} • {res.overs} ov"
                    )
                    phase_txt = (
                        "Early Middle (5–10 ov)"
                        if res.balls_bowled < 60
                        else "Late Middle (10–15 ov)"
                        if res.balls_bowled < 90
                        else "Death Overs (15–20 ov)"
                    )
                    st.markdown(
                        f'<div class="pred-card">'
                        f'<div class="pred-matchup">Projected Final Score • {tag}</div>'
                        f'<div class="pred-score">{res.predicted_score}</div>'
                        f'<div class="pred-summary">Dynamic 80% range: <b>{res.interval_low} – {res.interval_high}</b><br/>'
                        f"<b>{abs(delta)} runs {pace_word}</b> current run-rate pace ({res.projected_crr:.0f})</div>"
                        f'<span class="pred-chip">{html.escape(phase_txt)}</span>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    k1, k2, k3 = st.columns(3)
                    k1.metric("Run Rate", f"{(res.current_score * 6 / res.balls_bowled):.2f}")
                    k2.metric("Balls Left", f"{120 - res.balls_bowled}")
                    k3.metric("Wickets Left", f"{10 - res.wickets_lost}")
                    st.plotly_chart(
                        _build_forecast_chart(
                            res.current_score,
                            res.predicted_score,
                            res.interval_low,
                            res.interval_high,
                            res.projected_crr,
                            theme,
                        ),
                        width="stretch",
                    )
                    st.download_button(
                        "Download Forecast (JSON)",
                        data=json.dumps(
                            {"prediction": res.__dict__, "explanation": expl}, indent=2
                        ),
                        file_name=f"forecast_{TEAM_CODES.get(str(bat_tm), str(bat_tm))}_vs_{TEAM_CODES.get(str(bowl_tm), str(bowl_tm))}.json",
                        mime="application/json",
                    )

        # SHAP explanation bar chart
        if "expl" in locals() and expl["contributions"]:
            st.divider()
            st.markdown("#### Why Did the Model Predict This Score?")
            st.markdown(
                '<div class="section-hint">Top factors pushing the forecast up (teal) or down (coral) compared to an average T20I innings.</div>',
                unsafe_allow_html=True,
            )
            sh_df = pd.DataFrame(expl["contributions"]).iloc[::-1]
            sh_colors = [theme["teal"] if v >= 0 else theme["red"] for v in sh_df["impact"]]
            fig_sh = go.Figure(
                go.Bar(
                    x=sh_df["impact"],
                    y=sh_df["feature"],
                    orientation="h",
                    marker={"color": sh_colors},
                    text=[f"{v:+.1f}" for v in sh_df["impact"]],
                    textposition="outside",
                )
            )
            fig_sh.update_layout(
                title=f"Feature Impact (Baseline average: {expl['base_value']} runs)",
                xaxis={"title": "Impact on Final Score (Runs)"},
            )
            st.plotly_chart(_style_plotly(fig_sh, theme, height=320), width="stretch")

        # Historical Match Replay Worm Chart
        if T20I_REPLAYS_PATH.exists():
            replays = _load_json(str(T20I_REPLAYS_PATH))
            if replays:
                with st.expander("Replay Historical T20I Match (Over-by-Over Forecast Worm)"):
                    choice_label = st.selectbox(
                        "Pick an unseen test match", [r["label"] for r in replays]
                    )
                    rep = next(r for r in replays if r["label"] == choice_label)
                    rdf = pd.DataFrame(rep["points"])
                    fig_rep = go.Figure()
                    fig_rep.add_trace(
                        go.Scatter(
                            x=rdf["over"],
                            y=rdf["q90"],
                            mode="lines",
                            line={"width": 0},
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                    fig_rep.add_trace(
                        go.Scatter(
                            x=rdf["over"],
                            y=rdf["q10"],
                            mode="lines",
                            line={"width": 0},
                            fill="tonexty",
                            fillcolor=theme["range_fill"],
                            name="80% Dynamic Range",
                        )
                    )
                    fig_rep.add_trace(
                        go.Scatter(
                            x=rdf["over"],
                            y=rdf["predicted"],
                            mode="lines+markers",
                            name="Model Forecast",
                            line={"color": theme["accent"], "width": 2.5},
                        )
                    )
                    fig_rep.add_trace(
                        go.Scatter(
                            x=rdf["over"],
                            y=rdf["crr_pace"],
                            mode="lines",
                            name="Run-Rate Pace",
                            line={"color": theme["amber"], "dash": "dot"},
                        )
                    )
                    fig_rep.add_hline(
                        y=rep["actual_total"],
                        line_dash="dash",
                        line_color=theme["teal"],
                        annotation_text=f"Actual Final: {rep['actual_total']}",
                    )
                    fig_rep.update_layout(
                        title=rep["label"],
                        xaxis={"title": "Completed Overs"},
                        yaxis={"title": "Projected Total Runs"},
                    )
                    st.plotly_chart(_style_plotly(fig_rep, theme, height=360), width="stretch")

        with st.expander("How accurate is this forecast? (Benchmark & Tuning)"):
            rows = [
                {
                    "Model": name,
                    "Test MAE (runs)": v["test"]["mae"],
                    "Test RMSE (runs)": v["test"]["rmse"],
                    "R²": v["test"]["r2"],
                }
                for name, v in score_metrics["comparison"].items()
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.caption(
                f"Dynamic q10–q90 interval empirical coverage on unseen test matches: "
                f"**{score_metrics.get('quantile_80_coverage', 0) * 100:.1f}%**"
            )

# =====================================================================
# TAB 2: LIVE 2ND-INNINGS CHASE WIN PROBABILITY
# =====================================================================
with tab_wp:
    try:
        wp_model, wp_meta = _cached_wp_bundle()
        wp_metrics = _load_json(str(WIN_PROB_METRICS_PATH))
    except FileNotFoundError as exc:
        st.error(str(exc))
    else:
        st.markdown("#### Live IPL Chase Win Probability")
        st.markdown(
            '<div class="section-hint">Estimate the chasing side’s chances in real time during the 2nd innings.</div>',
            unsafe_allow_html=True,
        )
        wp_teams = wp_meta["teams"]
        wl, wr = st.columns([1.3, 1.2], gap="large")
        with wl, st.container(border=True):
            wc1, wc2 = st.columns(2)
            with wc1:
                wp_bat = st.selectbox(
                    "Chasing Team", wp_teams, index=wp_teams.index("MI") if "MI" in wp_teams else 0
                )
            with wc2:
                bowl_choices = [tm for tm in wp_teams if tm != wp_bat]
                wp_bowl = st.selectbox(
                    "Defending Team",
                    bowl_choices,
                    index=bowl_choices.index("CSK") if "CSK" in bowl_choices else 0,
                )
            wp_target = st.number_input("Target to Win", 50, 280, value=175)
            ws1, ws2 = st.columns(2)
            with ws1:
                wp_score = st.number_input("Current Score", 0, int(wp_target), value=110)
            with ws2:
                wp_wkts = st.slider("Wickets Lost", 0, 10, value=3, key="wp_wkts")
            wp_balls = st.slider("Legal Balls Bowled (out of 120)", 0, 120, value=78)

        with wr:
            wp_res = predict_win_probability(
                wp_bat,
                wp_bowl,
                int(wp_target),
                int(wp_score),
                int(wp_wkts),
                int(wp_balls),
                model=wp_model,
                metadata=wp_meta,
            )
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=wp_res.batting_win_prob,
                    number={"suffix": "%", "font": {"size": 46, "color": theme["accent"]}},
                    title={"text": f"{wp_bat} Win Probability"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": theme["accent"]},
                        "steps": [
                            {"range": [0, 35], "color": "rgba(248,113,113,0.20)"},
                            {"range": [35, 65], "color": "rgba(251,191,36,0.20)"},
                            {"range": [65, 100], "color": "rgba(45,212,191,0.22)"},
                        ],
                    },
                )
            )
            st.plotly_chart(_style_plotly(fig_gauge, theme, height=280), width="stretch")
            m1, m2, m3 = st.columns(3)
            m1.metric("Runs Needed", f"{wp_res.runs_needed}")
            m2.metric("Required RR", f"{wp_res.required_run_rate:.2f}")
            m3.metric("Current RR", f"{wp_res.current_run_rate:.2f}")

        if IPL_WIN_PROB_REPLAYS_PATH.exists():
            wp_replays = _load_json(str(IPL_WIN_PROB_REPLAYS_PATH))
            if wp_replays:
                st.divider()
                st.markdown("#### Classic IPL Chase Thriller Replays")
                picked_rep = st.selectbox(
                    "Select an unseen IPL thriller", [r["label"] for r in wp_replays]
                )
                rep = next(r for r in wp_replays if r["label"] == picked_rep)
                df_wp = pd.DataFrame(rep["points"])
                fig_wp = go.Figure()
                fig_wp.add_trace(
                    go.Scatter(
                        x=df_wp["over"],
                        y=df_wp["batting_win_pct"],
                        mode="lines+markers",
                        fill="tozeroy",
                        fillcolor=theme["range_fill"],
                        line={"color": theme["accent"], "width": 2.5},
                        name=f"{rep['batting_team']} Win %",
                        hovertemplate="Over %{x}<br>Win %: %{y:.1f}%<extra></extra>",
                    )
                )
                fig_wp.add_hline(y=50, line_dash="dash", line_color=theme["muted"])
                fig_wp.update_layout(
                    title=f"{rep['label']} • {rep['venue']}",
                    xaxis={"title": "Over"},
                    yaxis={"title": "Chasing Team Win %", "range": [0, 100]},
                )
                st.plotly_chart(_style_plotly(fig_wp, theme, height=340), width="stretch")

        with st.expander("Win-Probability Model Accuracy"):
            st.dataframe(
                pd.DataFrame(
                    [{"Model": k, **v["test"]} for k, v in wp_metrics["comparison"].items()]
                ),
                width="stretch",
                hide_index=True,
            )

# =====================================================================
# TAB 3: IPL PLAYERS (SEARCH, PHASES, RADAR COMPARE, GMM, SIMILAR)
# =====================================================================
with tab_players:
    if not (BATSMEN_CLUSTERS_PATH.exists() and BOWLERS_CLUSTERS_PATH.exists()):
        st.error("Run `cricket-analytics cluster` first.")
    else:
        bat_df = _load_csv(str(BATSMEN_CLUSTERS_PATH))
        bowl_df = _load_csv(str(BOWLERS_CLUSTERS_PATH))
        ar_df = _load_csv(str(ALL_ROUNDERS_PATH))
        gmm_bat = _load_csv(str(IPL_GMM_BATTERS_PATH)) if IPL_GMM_BATTERS_PATH.exists() else None
        gmm_bowl = _load_csv(str(IPL_GMM_BOWLERS_PATH)) if IPL_GMM_BOWLERS_PATH.exists() else None
        ph_bat = _load_csv(str(IPL_PHASE_BATTERS_PATH)) if IPL_PHASE_BATTERS_PATH.exists() else None
        ph_bowl = (
            _load_csv(str(IPL_PHASE_BOWLERS_PATH)) if IPL_PHASE_BOWLERS_PATH.exists() else None
        )

        with st.container(border=True):
            f1, f2, f3 = st.columns([1.4, 1.1, 1.2])
            with f1:
                search_q = st.text_input(
                    "Search player", placeholder="e.g., Kohli, Malinga, Gayle..."
                ).strip()
            all_countries = sorted(
                set(bat_df["Country"].dropna().astype(str))
                | set(bowl_df["Country"].dropna().astype(str))
            )
            with f2:
                sel_countries = st.multiselect(
                    "Country", options=all_countries, placeholder="All countries"
                )
            with f3:
                role_view = st.radio(
                    "View", ["Batsmen", "Bowlers", "Side by Side"], index=2, horizontal=True
                )

        fb = bat_df.copy()
        fw = bowl_df.copy()
        if sel_countries:
            fb = fb[fb["Country"].isin(sel_countries)]
            fw = fw[fw["Country"].isin(sel_countries)]
        if search_q:
            fb = fb[fb["Player_Name"].astype(str).str.contains(search_q, case=False, na=False)]
            fw = fw[fw["Player_Name"].astype(str).str.contains(search_q, case=False, na=False)]

        def _make_bat_scatter():
            return _style_plotly(
                px.scatter(
                    fb,
                    x="Strike_Rate",
                    y="Runs",
                    color="archetype",
                    size="Runs_Per_Innings",
                    color_discrete_sequence=colors,
                    hover_name="Player_Name",
                    hover_data={
                        "Country": True,
                        "Balls_Faced": True,
                        "Batting_Avg": True,
                        "Boundary_Pct": True,
                    },
                    title=f"IPL Batters ({len(fb)} shown)",
                    labels={"Strike_Rate": "Strike Rate", "archetype": "Style"},
                ),
                theme,
                height=410,
            )

        def _make_bowl_scatter():
            return _style_plotly(
                px.scatter(
                    fw,
                    x="Econ_Rate",
                    y="Wickets",
                    color="archetype",
                    size="Overs",
                    color_discrete_sequence=colors,
                    hover_name="Player_Name",
                    hover_data={
                        "Country": True,
                        "Bowling_Skill": True,
                        "Overs": True,
                        "Dot_Ball_Pct": True,
                    },
                    title=f"IPL Bowlers ({len(fw)} shown)",
                    labels={"Econ_Rate": "Economy (Lower = Better)", "archetype": "Style"},
                ),
                theme,
                height=410,
            )

        if role_view == "Batsmen":
            st.plotly_chart(_make_bat_scatter(), width="stretch")
        elif role_view == "Bowlers":
            st.plotly_chart(_make_bowl_scatter(), width="stretch")
        else:
            lc, rc = st.columns(2, gap="medium")
            with lc:
                st.plotly_chart(_make_bat_scatter(), width="stretch")
            with rc:
                st.plotly_chart(_make_bowl_scatter(), width="stretch")

        # Spotlight: GMM soft roles + Phase Splits + Similar Players
        with st.container(border=True):
            st.markdown("##### Player Scouting Spotlight")
            all_names = sorted(
                set(bat_df["Player_Name"].dropna().astype(str))
                | set(bowl_df["Player_Name"].dropna().astype(str))
            )
            picked = st.selectbox(
                "Inspect player",
                all_names,
                index=all_names.index("V Kohli") if "V Kohli" in all_names else 0,
            )
            sp_l, sp_r = st.columns([1.25, 1.15], gap="large")
            b_hit = bat_df[bat_df["Player_Name"] == picked]
            w_hit = bowl_df[bowl_df["Player_Name"] == picked]

            with sp_l:
                chips = []
                stats_lines = []
                country_str = ""
                if not b_hit.empty:
                    br = b_hit.iloc[0]
                    country_str = str(br["Country"])
                    chips.append(str(br["archetype"]))
                    stats_lines.append(
                        f"Batting: {int(br['Runs']):,} runs • SR {br['Strike_Rate']:.1f} • "
                        f"Avg {br['Batting_Avg']:.1f} • Boundaries {br['Boundary_Pct']:.1f}%"
                    )
                if not w_hit.empty:
                    wr = w_hit.iloc[0]
                    country_str = country_str or str(wr["Country"])
                    chips.append(str(wr["archetype"]))
                    stats_lines.append(
                        f"Bowling: {int(wr['Wickets'])} wkts • Econ {wr['Econ_Rate']:.2f} • "
                        f"{wr['Overs']:.0f} ov • Dots {wr['Dot_Ball_Pct']:.1f}%"
                    )
                chip_html = " ".join(
                    f'<span class="spotlight-role">{html.escape(c)}</span>' for c in chips
                )
                desc = " ".join(ARCHETYPE_DESCRIPTIONS.get(c, "") for c in chips)
                st.markdown(
                    f'<div class="spotlight-card">{chip_html}'
                    f'<div class="squad-name">{html.escape(picked)} ({html.escape(country_str)})</div>'
                    f'<div class="squad-meta" style="margin-top:0.35rem">{"<br/>".join(html.escape(s) for s in stats_lines)}</div>'
                    f'<div class="squad-meta" style="margin-top:0.35rem">{html.escape(desc)}</div></div>',
                    unsafe_allow_html=True,
                )

                # Soft style probabilities (GMM)
                if not b_hit.empty and gmm_bat is not None:
                    gm = gmm_bat[gmm_bat["Player_Name"] == picked]
                    if not gm.empty:
                        pcols = [c for c in gm.columns if c.startswith("prob_")]
                        pvals = {c.replace("prob_", ""): float(gm.iloc[0][c]) for c in pcols}
                        top_probs = ", ".join(
                            f"{k}: {v:.0f}%"
                            for k, v in sorted(pvals.items(), key=lambda x: -x[1])
                            if v >= 5
                        )
                        st.caption(f"Style blend (soft model): {top_probs}")
                elif not w_hit.empty and gmm_bowl is not None:
                    gm = gmm_bowl[gmm_bowl["Player_Name"] == picked]
                    if not gm.empty:
                        pcols = [c for c in gm.columns if c.startswith("prob_")]
                        pvals = {c.replace("prob_", ""): float(gm.iloc[0][c]) for c in pcols}
                        top_probs = ", ".join(
                            f"{k}: {v:.0f}%"
                            for k, v in sorted(pvals.items(), key=lambda x: -x[1])
                            if v >= 5
                        )
                        st.caption(f"Style blend (soft model): {top_probs}")

                # Phase-wise breakdown table
                if not b_hit.empty and ph_bat is not None:
                    pb_sub = ph_bat[ph_bat["Player_Name"] == picked][
                        ["Phase", "Runs", "Balls_Faced", "Strike_Rate", "Boundary_Pct"]
                    ]
                    if not pb_sub.empty:
                        st.markdown("**Phase Breakdown (Batting)**")
                        st.dataframe(pb_sub, width="stretch", hide_index=True)
                elif not w_hit.empty and ph_bowl is not None:
                    pw_sub = ph_bowl[ph_bowl["Player_Name"] == picked][
                        ["Phase", "Overs", "Wickets", "Econ_Rate", "Dot_Ball_Pct"]
                    ]
                    if not pw_sub.empty:
                        st.markdown("**Phase Breakdown (Bowling)**")
                        st.dataframe(pw_sub, width="stretch", hide_index=True)

            with sp_r:
                sim_role = "batsman" if not b_hit.empty else "bowler"
                sim_df = bat_df if sim_role == "batsman" else bowl_df
                st.markdown("**Closest Similar Players**")
                neighbors = find_similar_players(picked, role=sim_role, top_n=5, df=sim_df)
                st.dataframe(
                    pd.DataFrame(neighbors).rename(
                        columns={
                            "player_name": "Player",
                            "country": "Country",
                            "archetype": "Style",
                            "similarity_pct": "Match %",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

        # Head-to-Head Percentile Radar Chart
        st.divider()
        st.markdown("#### Compare Two Players Side by Side (Percentile Radar)")
        cmp_role = st.radio("Compare role", ["Batsmen", "Bowlers"], horizontal=True, key="cmp_role")
        if cmp_role == "Batsmen":
            pool = bat_df
            names_pool = sorted(pool["Player_Name"].unique().tolist())
            metrics_cols = [
                "Runs",
                "Strike_Rate",
                "Runs_Per_Innings",
                "Batting_Avg",
                "Boundary_Pct",
            ]
            labels = ["Total Runs", "Strike Rate", "Runs/Inn", "Average", "Boundary %"]
            invert = set()
            d1_idx = names_pool.index("V Kohli") if "V Kohli" in names_pool else 0
            d2_idx = names_pool.index("AB de Villiers") if "AB de Villiers" in names_pool else 1
        else:
            pool = bowl_df
            names_pool = sorted(pool["Player_Name"].unique().tolist())
            metrics_cols = ["Wickets", "Econ_Rate", "Overs", "Dot_Ball_Pct"]
            labels = ["Wickets", "Economy (Inv)", "Overs", "Dot Ball %"]
            invert = {"Econ_Rate"}
            d1_idx = names_pool.index("SL Malinga") if "SL Malinga" in names_pool else 0
            d2_idx = names_pool.index("DW Steyn") if "DW Steyn" in names_pool else 1

        cp1, cp2 = st.columns(2)
        with cp1:
            p_a = st.selectbox("Player A", names_pool, index=d1_idx)
        with cp2:
            p_b = st.selectbox("Player B", names_pool, index=d2_idx)

        def _pct_vec(pname: str) -> list[float]:
            row = pool[pool["Player_Name"] == pname].iloc[0]
            vals = []
            for mc in metrics_cols:
                rank = float((pool[mc] <= row[mc]).mean() * 100.0)
                vals.append(round(100.0 - rank if mc in invert else rank, 1))
            return vals + [vals[0]]

        fig_rad = go.Figure()
        for nm, clr in ((p_a, theme["accent"]), (p_b, theme["amber"])):
            fig_rad.add_trace(
                go.Scatterpolar(
                    r=_pct_vec(nm),
                    theta=labels + [labels[0]],
                    fill="toself",
                    name=nm,
                    line={"color": clr, "width": 2},
                )
            )
        fig_rad.update_layout(
            polar={"radialaxis": {"visible": True, "range": [0, 100]}},
            title=f"{p_a} vs {p_b} (Percentile Rank Among Qualified IPL Players)",
        )
        st.plotly_chart(_style_plotly(fig_rad, theme, height=400), width="stretch")

        with st.expander("Download & Browse Full Player Tables"):
            tb1, tb2, tb3 = st.tabs(["Batsmen", "Bowlers", "All-Rounders"])
            with tb1:
                st.download_button(
                    "Export Batsmen CSV", fb.to_csv(index=False), "ipl_batsmen.csv", "text/csv"
                )
                st.dataframe(
                    fb[
                        [
                            "Player_Name",
                            "Country",
                            "archetype",
                            "Runs",
                            "Balls_Faced",
                            "Strike_Rate",
                            "Batting_Avg",
                            "Boundary_Pct",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )
            with tb2:
                st.download_button(
                    "Export Bowlers CSV", fw.to_csv(index=False), "ipl_bowlers.csv", "text/csv"
                )
                st.dataframe(
                    fw[
                        [
                            "Player_Name",
                            "Country",
                            "archetype",
                            "Bowling_Skill",
                            "Wickets",
                            "Overs",
                            "Econ_Rate",
                            "Dot_Ball_Pct",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )
            with tb3:
                st.download_button(
                    "Export All-Rounders CSV",
                    ar_df.to_csv(index=False),
                    "ipl_all_rounders.csv",
                    "text/csv",
                )
                st.dataframe(
                    ar_df[
                        [
                            "Player_Name",
                            "Country",
                            "Runs",
                            "Strike_Rate",
                            "Wickets",
                            "Econ_Rate",
                            "All_Round_Score",
                        ]
                    ].head(30),
                    width="stretch",
                    hide_index=True,
                )

# =====================================================================
# TAB 4: MATCHUPS, PARTNERSHIPS, FIELDING & CONSTRAINT-AWARE XI OPTIMIZER
# =====================================================================
with tab_matchups:
    bbb_raw, players_raw = _cached_ipl_raw()
    st.markdown("#### Batter vs. Bowler Head-to-Head")
    p_names = sorted(players_raw["Player_Name"].dropna().astype(str).unique().tolist())
    mh1, mh2 = st.columns(2)
    with mh1:
        m_bat = st.selectbox(
            "Batter", p_names, index=p_names.index("V Kohli") if "V Kohli" in p_names else 0
        )
    with mh2:
        m_bowl = st.selectbox(
            "Bowler", p_names, index=p_names.index("SL Malinga") if "SL Malinga" in p_names else 1
        )

    mu = get_head_to_head_matchup(m_bat, m_bowl, bbb_raw, players_raw)
    if mu["balls"] == 0:
        st.info(f"{m_bat} and {m_bowl} did not face each other in the 2008–2016 IPL dataset.")
    else:
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("Runs", mu["runs"])
        mc2.metric("Balls Faced", mu["balls"])
        mc3.metric("Strike Rate", f"{mu['strike_rate']:.1f}")
        mc4.metric("Dismissals", mu["dismissals"])
        mc5.metric("4s / 6s", f"{mu['fours']} / {mu['sixes']}")
        if mu["phases"]:
            st.dataframe(pd.DataFrame(mu["phases"]), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Constraint-Aware Dream XI / Fantasy Optimizer")
    st.markdown(
        '<div class="section-hint">Uses integer linear optimization to build the highest-value valid 11-player IPL squad.</div>',
        unsafe_allow_html=True,
    )
    if IPL_PLAYER_ROLES_PATH.exists():
        roles_df = _load_csv(str(IPL_PLAYER_ROLES_PATH))
        with st.container(border=True):
            oc1, oc2, oc3, oc4 = st.columns(4)
            with oc1:
                max_ov = st.slider("Max Overseas", 0, 7, value=4)
            with oc2:
                budget = st.slider("Budget (Credits)", 88.0, 125.0, value=105.0, step=0.5)
            with oc3:
                min_wk = st.slider("Min Keepers", 1, 3, value=1)
            with oc4:
                max_tm = st.slider("Max From 1 Team", 2, 7, value=4)

        try:
            xi = optimize_dream_xi(
                roles_df,
                max_overseas=max_ov,
                budget_credits=budget,
                min_keepers=min_wk,
                max_per_team=max_tm,
            )
            xi_sum1, xi_sum2, xi_sum3 = st.columns(3)
            xi_sum1.metric("Total Value Score", f"{xi['Value_Score'].sum():.1f}")
            xi_sum2.metric("Credits Used", f"{xi['Credits'].sum():.1f} / {budget:.1f}")
            xi_sum3.metric("Overseas Players", f"{int(xi['Is_Overseas'].sum())} / {max_ov}")

            show_cols = [
                "Captain",
                "Player_Name",
                "Primary_Role",
                "Team",
                "Country",
                "Runs",
                "Strike_Rate",
                "Wickets",
                "Econ_Rate",
                "Credits",
                "Value_Score",
            ]
            st.dataframe(xi[show_cols], width="stretch", hide_index=True)
            st.download_button(
                "Download Dream XI (CSV)",
                xi[show_cols].to_csv(index=False),
                "ipl_dream_xi.csv",
                "text/csv",
            )
        except ValueError as exc:
            st.warning(str(exc))

    st.divider()
    pf1, pf2 = st.columns(2, gap="medium")
    with pf1:
        st.markdown("##### Top Batting Partnerships")
        if IPL_PARTNERSHIPS_PATH.exists():
            st.dataframe(
                _load_csv(str(IPL_PARTNERSHIPS_PATH)).head(15), width="stretch", hide_index=True
            )
    with pf2:
        st.markdown("##### Top Fielders & Keepers")
        if IPL_FIELDING_PATH.exists():
            st.dataframe(
                _load_csv(str(IPL_FIELDING_PATH)).head(15)[
                    [
                        "Player_Name",
                        "Country",
                        "Catches",
                        "Run_Outs",
                        "Stumpings",
                        "Total_Dismissals",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

# =====================================================================
# TAB 5: VENUES, TOSS, TEAM H2H & SEASON TRENDS
# =====================================================================
with tab_venues:
    v1, v2 = st.columns(2, gap="medium")
    with v1:
        st.markdown("#### Stadium Scoring & Chase Advantage")
        if IPL_VENUE_STATS_PATH.exists():
            vdf = _load_csv(str(IPL_VENUE_STATS_PATH)).head(12)
            fig_v = px.bar(
                vdf.sort_values("Avg_1st_Innings"),
                x="Avg_1st_Innings",
                y="Venue_Name",
                color="Chase_Win_Pct",
                color_continuous_scale="Tealgrn",
                orientation="h",
                title="Top Venues by Average 1st-Innings Score",
                labels={
                    "Avg_1st_Innings": "Avg Score",
                    "Venue_Name": "",
                    "Chase_Win_Pct": "Chase Win %",
                },
            )
            st.plotly_chart(_style_plotly(fig_v, theme, height=430), width="stretch")

    with v2:
        st.markdown("#### Season-by-Season Run-Rate Trend")
        if IPL_SEASON_TRENDS_PATH.exists():
            sdf = _load_csv(str(IPL_SEASON_TRENDS_PATH))
            fig_s = px.line(
                sdf,
                x="Season_Year",
                y="Avg_Run_Rate",
                markers=True,
                color_discrete_sequence=[theme["accent"]],
                title="IPL Scoring Rate Evolution (2008–2016)",
                labels={"Season_Year": "Season", "Avg_Run_Rate": "Avg Run Rate"},
            )
            st.plotly_chart(_style_plotly(fig_s, theme, height=260), width="stretch")
            st.dataframe(
                sdf[["Season_Year", "Matches", "Avg_Run_Rate", "Orange_Cap", "Purple_Cap", "MVP"]],
                width="stretch",
                hide_index=True,
            )

    if IPL_TEAM_H2H_PATH.exists():
        st.markdown("#### Franchise Head-to-Head Wins Matrix")
        h2h_df = _load_csv(str(IPL_TEAM_H2H_PATH)).set_index("Winner")
        fig_hm = px.imshow(
            h2h_df,
            text_auto=True,
            color_continuous_scale="Blues",
            aspect="auto",
            title="Row Team Wins Against Column Team (2008–2016)",
        )
        st.plotly_chart(_style_plotly(fig_hm, theme, height=440), width="stretch")

# =====================================================================
# TAB 6: ODI CLASSICS & DATA QUALITY
# =====================================================================
with tab_odi:
    o_l, o_r = st.columns([1.25, 1.0], gap="large")
    with o_l:
        st.markdown("#### ODI Career Batting Groups")
        if ODI_CLUSTERS_PATH.exists() and ODI_METRICS_PATH.exists():
            odi_df = _load_csv(str(ODI_CLUSTERS_PATH))
            odi_metrics = _load_json(str(ODI_METRICS_PATH))
            oq = st.text_input(
                "Search ODI player", placeholder="e.g., Tendulkar, Ponting..."
            ).strip()
            odi_show = odi_df.copy()
            if oq:
                odi_show = odi_show[
                    odi_show["Player"].astype(str).str.contains(oq, case=False, na=False)
                ]
            odi_show["Group"] = odi_show["Cluster_ID"].map(lambda c: f"Group {int(c) + 1}")
            st.plotly_chart(
                _style_plotly(
                    px.scatter(
                        odi_show,
                        x="SR",
                        y="Ave",
                        color="Group",
                        size="Runs",
                        color_discrete_sequence=colors,
                        hover_name="Player",
                        hover_data={"Span": True, "Mat": True, "Runs": True, "100": True},
                        title=f"ODI Batters ({len(odi_show)} of {odi_metrics['players_count']})",
                    ),
                    theme,
                    height=390,
                ),
                width="stretch",
            )
    with o_r:
        st.markdown("#### Data Cleaning Funnel")
        if FEATURE_AUDIT_PATH.exists():
            audit = _load_json(str(FEATURE_AUDIT_PATH))
            ff = go.Figure(
                go.Funnel(
                    y=[
                        "Raw T20I Rows",
                        "1st Innings Only",
                        "Valid Overs (0–19)",
                        "Complete ≥5-Over Rows",
                    ],
                    x=[
                        audit["raw_rows"],
                        audit["after_first_innings_rows"],
                        audit["after_valid_over_rows"],
                        audit["clean_rows"],
                    ],
                    textinfo="value+percent initial",
                    marker={"color": [colors[0], colors[2], colors[1], colors[3]]},
                )
            )
            ff.update_layout(title="Deliveries Retained After Quality Filtering")
            st.plotly_chart(_style_plotly(ff, theme, height=310), width="stretch")

        if VALIDATION_REPORT_PATH.exists():
            vr = _load_json(str(VALIDATION_REPORT_PATH))
            v_ok = "Passed" if vr["all_passed"] else "Issues Found"
            st.metric(
                "Automated Schema Checks", f"{vr['passed_datasets']}/{vr['total_datasets']} {v_ok}"
            )

    with st.expander("Technical Details: Validation & Hyperparameter Tuning"):
        if VALIDATION_REPORT_PATH.exists():
            vr = _load_json(str(VALIDATION_REPORT_PATH))
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Dataset": c["dataset"],
                            "Rows": c["rows"],
                            "Passed": c["passed"],
                            "Warnings": "; ".join(c["warnings"]) or "None",
                        }
                        for c in vr["checks"]
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        if OPTUNA_TUNING_PATH.exists():
            ot = _load_json(str(OPTUNA_TUNING_PATH))
            st.caption(
                f"Optuna TPE tuned **{ot['model']}** (`alpha={ot['best_alpha']}`, "
                f"best 5-fold CV MAE = **{ot['best_cv_mae']:.3f}**)."
            )
            st.dataframe(pd.DataFrame(ot["trials"]), width="stretch", hide_index=True)

st.divider()
st.caption(
    "Data sources: Cricsheet-derived T20I records • Kaggle IPL Dataset (2008–2016) • "
    "ESPNcricinfo ODI career stats. Built by K Omkar Prasad."
)
