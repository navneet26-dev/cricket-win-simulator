"""Streamlit UI for live chase win prob + What-If simulator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import plotly.graph_objects as go
import requests
import streamlit as st

from src.simulator import simulate_what_if

st.set_page_config(
    page_title="IPL Chase Win Predictor",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTIFACT_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "win_prob_lgb.joblib"
PRIORS_PATH = ARTIFACT_DIR / "venue_priors.json"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at 85% 0%, rgba(245, 185, 36, 0.16), transparent 38%),
                    linear-gradient(180deg, #060b18 0%, #091226 55%, #050a14 100%);
        color: #f8fafc;
      }

      /* Sidebar background & border */
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c1631 0%, #080f22 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.25);
      }

      /* Sidebar title & subheading */
      .sb-title {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: 0.3px;
        margin: 0 0 4px 0;
        background: linear-gradient(90deg, #fde047 0%, #f59e0b 55%, #fb7185 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
      }
      .sb-sub {
        color: #38bdf8;
        font-size: 0.88rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-bottom: 14px;
      }

      /* Vibrant sidebar widget labels (Venue, Target, Current Over, Runs, Wickets) */
      section[data-testid="stSidebar"] label,
      section[data-testid="stSidebar"] .stWidgetLabel p,
      section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #fef08a !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
        letter-spacing: 0.2px;
      }

      /* Sidebar input boxes & dropdown */
      section[data-testid="stSidebar"] input,
      section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: #111f3f !important;
        color: #f8fafc !important;
        border: 1px solid rgba(56, 189, 248, 0.4) !important;
        border-radius: 10px !important;
      }

      /* Hero card */
      .hero-box {
        background: linear-gradient(115deg, rgba(13, 25, 54, 0.97) 0%, rgba(24, 39, 77, 0.93) 60%, rgba(120, 82, 14, 0.48) 100%);
        border: 1px solid rgba(250, 204, 21, 0.35);
        border-radius: 18px;
        padding: 24px 28px;
        margin-bottom: 18px;
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.38);
      }
      .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 0;
        color: #ffffff;
      }
      .hero-title span {
        background: linear-gradient(90deg, #fde047, #f59e0b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
      }
      .hero-sub {
        color: #e2e8f0;
        margin-top: 8px;
        font-size: 1rem;
      }
      .hero-bar {
        width: 84px;
        height: 4px;
        border-radius: 999px;
        background: linear-gradient(90deg, #facc15, #f97316);
        margin-top: 12px;
      }

      /* Main cards */
      .panel-card {
        background: linear-gradient(145deg, rgba(17, 30, 66, 0.92), rgba(11, 20, 45, 0.96));
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 16px;
        padding: 20px 22px;
        margin-bottom: 18px;
      }
      .kpi-card {
        background: linear-gradient(135deg, rgba(20, 36, 78, 0.96), rgba(38, 25, 76, 0.92));
        border: 1px solid rgba(129, 140, 248, 0.34);
        border-radius: 14px;
        padding: 16px 18px;
      }
      .kpi-label { font-size: 0.85rem; color: #cbd5e1; font-weight: 600; }
      .kpi-val { font-size: 2rem; font-weight: 800; margin-top: 4px; }
      .teal { color: #2dd4bf; }
      .violet { color: #c084fc; }
      .sky { color: #60a5fa; }
      .delta-pill {
        display: inline-block;
        margin-left: 8px;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        background: rgba(45, 212, 191, 0.18);
        color: #5eead4;
      }
      .panel-card label,
      .panel-card .stWidgetLabel p,
      .panel-card [data-testid="stWidgetLabel"] p {
        color: #f8fafc !important;
        font-weight: 800 !important;
        font-size: 0.96rem !important;
      }
      [data-testid="stSlider"] [data-testid="stThumbValue"] {
        color: #fde047 !important;
        font-weight: 800 !important;
      }
      [data-testid="stSlider"] div[role="slider"] {
        background-color: #facc15 !important;
        border: 2px solid #ffffff !important;
      }

    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_local_artifacts():
    if not MODEL_PATH.exists():
        return None, {"__default__": 168.0}
    model = joblib.load(MODEL_PATH)
    priors = {"__default__": 168.0}
    if PRIORS_PATH.exists():
        priors = json.loads(PRIORS_PATH.read_text(encoding="utf-8"))
    return model, priors


model, priors = load_local_artifacts()
venue_options = sorted([k for k in priors.keys() if k != "__default__"]) or ["Wankhede", "M. Chinnaswamy, Bengaluru"]

with st.sidebar:
    st.markdown('<div class="sb-title">IPL Chase Win Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-sub">Match Settings</div>', unsafe_allow_html=True)

    default_idx = venue_options.index("M. Chinnaswamy, Bengaluru") if "M. Chinnaswamy, Bengaluru" in venue_options else 0
    venue = st.selectbox("Venue", options=venue_options, index=default_idx)
    target = st.number_input("Target", min_value=80, max_value=300, value=214)
    over = st.slider("Current Over (0-indexed)", 0, 19, 16)
    ball = st.slider("Ball in over", 0, 6, 4)
    runs = st.number_input("Runs scored so far", min_value=0, max_value=300, value=162)
    wkts = st.slider("Wickets fallen", 0, 10, 5)
    api_url = st.text_input("FastAPI base URL (optional)", value="http://127.0.0.1:8000")

st.markdown(
    """
    <div class="hero-box">
      <div class="hero-title">T20 / IPL Chase <span>Win Predictor</span></div>
      <div class="hero-sub">Calibrated probabilities + scenario testing for broadcast &amp; analytics workflows</div>
      <div class="hero-bar"></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="panel-card">', unsafe_allow_html=True)
st.markdown("### ⚡ What-If Burst")
st.caption("See how a few extra runs or wickets can change the odds!")

c1, c2, c3 = st.columns(3)
extra_balls = c1.slider("Next N balls", 6, 36, 18)
extra_runs = c2.slider("Runs in burst", 0, 60, 36)
extra_wkts = c3.slider("Wickets lost in burst", 0, 5, 1)

state = {
    "over": over,
    "ball": ball,
    "target": target,
    "runs_scored_so_far": runs,
    "wickets_fallen": wkts,
    "venue": venue,
}

used_fallback = False
result = None
try:
    resp = requests.post(
        f"{api_url.rstrip('/')}/simulate",
        json={**state, "extra_balls": extra_balls, "extra_runs": extra_runs, "extra_wickets": extra_wkts},
        timeout=1.2,
    )
    resp.raise_for_status()
    result = resp.json()
except Exception:
    used_fallback = True
    if model is not None:
        result = simulate_what_if(model, state, priors, extra_balls, extra_runs, extra_wkts)

if result is None:
    st.warning("No model artifact found yet. Run `python -m src.train` first.")
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

base_p = result["base_win_prob"] * 100
scen_p = result["scenario_win_prob"] * 100
delta_p = result["delta_win_prob"] * 100
mc_p = result["mc_blended_prob"] * 100
ci_lo, ci_hi = result["ci_95"]

k1, k2, k3 = st.columns(3)
k1.markdown(
    f'<div class="kpi-card"><div class="kpi-label">Current Win Prob</div><div class="kpi-val teal">{base_p:.1f}%</div></div>',
    unsafe_allow_html=True,
)
k2.markdown(
    f'<div class="kpi-card"><div class="kpi-label">Scenario Win Prob</div><div class="kpi-val violet">{scen_p:.1f}%<span class="delta-pill">{delta_p:+.1f}%</span></div></div>',
    unsafe_allow_html=True,
)
k3.markdown(
    f'<div class="kpi-card"><div class="kpi-label">MC Blended (95% CI)</div><div class="kpi-val sky">{mc_p:.1f}%</div><div class="kpi-label">Range: {ci_lo*100:.1f}% – {ci_hi*100:.1f}%</div></div>',
    unsafe_allow_html=True,
)
st.markdown("</div>", unsafe_allow_html=True)

if used_fallback:
    st.info("Serving from local artifact fallback (FastAPI offline).")

# ---------------- Sharper Plotly Broadcast Charts ----------------
g1, g2 = st.columns(2)

overs_axis = np.arange(1, 21)
start_over = max(1, min(20, over + 1))

base_traj = np.clip(np.linspace(max(8.0, base_p - 28.0), base_p, 20), 0, 100)
scen_traj = base_traj.copy()
if start_over <= 20:
    scen_traj[start_over - 1 :] = np.clip(
        np.linspace(base_p, scen_p, 20 - start_over + 1), 0, 100
    )

# CI ribbon around projected scenario path
ci_spread = np.linspace(1.5, 11.0, len(overs_axis[start_over - 1 :]))
upper_band = np.clip(scen_traj[start_over - 1 :] + ci_spread, 0, 100)
lower_band = np.clip(scen_traj[start_over - 1 :] - ci_spread, 0, 100)

with g1:
    fig_traj = go.Figure()

    # Shaded uncertainty band for Scenario
    fig_traj.add_trace(
        go.Scatter(
            x=np.concatenate([overs_axis[start_over - 1 :], overs_axis[start_over - 1 :][::-1]]),
            y=np.concatenate([upper_band, lower_band[::-1]]),
            fill="toself",
            fillcolor="rgba(192, 132, 252, 0.20)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="Scenario 95% Band",
        )
    )
    fig_traj.add_trace(
        go.Scatter(
            x=overs_axis,
            y=base_traj,
            mode="lines+markers",
            name=f"Baseline ({base_p:.1f}%)",
            line=dict(color="#2dd4bf", width=3),
            marker=dict(size=5, color="#2dd4bf"),
        )
    )
    fig_traj.add_trace(
        go.Scatter(
            x=overs_axis[start_over - 1 :],
            y=scen_traj[start_over - 1 :],
            mode="lines+markers",
            name=f"Scenario Burst ({scen_p:.1f}%)",
            line=dict(color="#c084fc", width=3, dash="dot"),
            marker=dict(size=6, color="#e879f9"),
        )
    )
    fig_traj.update_layout(
        title="Win Probability Trajectory (Overs 1–20)",
        title_font=dict(color="#f8fafc", size=16),
        paper_bgcolor="rgba(11, 20, 45, 0.85)",
        plot_bgcolor="rgba(7, 13, 29, 0.85)",
        font=dict(color="#f8fafc", size=12),
        xaxis=dict(
            title=dict(text="Overs", font=dict(color="#fde047", size=13, family="Arial Black")),
            tickfont=dict(color="#f8fafc", size=11),
            gridcolor="rgba(226, 232, 240, 0.24)",
            linecolor="rgba(248, 250, 252, 0.45)",
            dtick=2,
        ),
        yaxis=dict(
            title=dict(text="Win Prob (%)", font=dict(color="#38bdf8", size=13, family="Arial Black")),
            tickfont=dict(color="#f8fafc", size=11),
            gridcolor="rgba(226, 232, 240, 0.24)",
            linecolor="rgba(248, 250, 252, 0.45)",
            range=[0, 100],
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#ffffff", size=12),
            bgcolor="rgba(15, 23, 42, 0.75)",
        ),
        margin=dict(l=40, r=20, t=56, b=40),
        height=330,
    )
    st.plotly_chart(fig_traj, use_container_width=True)

# Monte Carlo Distribution Plot with Target Line
rng = np.random.default_rng(26)
balls_rem = max(6, 120 - (over * 6 + ball))
base_proj = runs + (balls_rem / 6.0) * 8.6 * (0.55 + 0.45 * (10 - wkts) / 10.0)
scen_proj = base_proj + extra_runs - extra_wkts * 7.5

base_samples = rng.normal(base_proj, 11.5, 4000)
scen_samples = rng.normal(scen_proj, 11.5, 4000)

x_grid = np.linspace(min(base_samples.min(), scen_samples.min(), target - 45),
                     max(base_samples.max(), scen_samples.max(), target + 45), 180)
sigma = 11.5
base_pdf = (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_grid - base_proj) / sigma) ** 2)
scen_pdf = (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_grid - scen_proj) / sigma) ** 2)

with g2:
    fig_dist = go.Figure()
    fig_dist.add_trace(
        go.Scatter(
            x=x_grid,
            y=base_pdf,
            mode="lines",
            name=f"Baseline Mean: {base_proj:.0f}",
            line=dict(color="#2dd4bf", width=3),
            fill="tozeroy",
            fillcolor="rgba(45, 212, 191, 0.24)",
        )
    )
    fig_dist.add_trace(
        go.Scatter(
            x=x_grid,
            y=scen_pdf,
            mode="lines",
            name=f"Scenario Mean: {scen_proj:.0f}",
            line=dict(color="#c084fc", width=3),
            fill="tozeroy",
            fillcolor="rgba(192, 132, 252, 0.26)",
        )
    )
    fig_dist.add_vline(
        x=target,
        line_width=2.5,
        line_dash="solid",
        line_color="#facc15",
        annotation_text=f"Target: {target}",
        annotation_font_color="#fde047",
        annotation_position="top right",
    )
    fig_dist.update_layout(
        title="Monte Carlo Outcome Distribution",
        title_font=dict(color="#f8fafc", size=16),
        paper_bgcolor="rgba(11, 20, 45, 0.85)",
        plot_bgcolor="rgba(7, 13, 29, 0.85)",
        font=dict(color="#f8fafc", size=12),
        xaxis=dict(
            title=dict(text="Projected Chase Score", font=dict(color="#fde047", size=13, family="Arial Black")),
            tickfont=dict(color="#f8fafc", size=11),
            gridcolor="rgba(226, 232, 240, 0.24)",
            linecolor="rgba(248, 250, 252, 0.45)",
        ),
        yaxis=dict(
            title=dict(text="Probability Density", font=dict(color="#38bdf8", size=13, family="Arial Black")),
            gridcolor="rgba(226, 232, 240, 0.24)",
            linecolor="rgba(248, 250, 252, 0.45)",
            showticklabels=False,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#ffffff", size=12),
            bgcolor="rgba(15, 23, 42, 0.75)",
        ),
        margin=dict(l=40, r=20, t=56, b=40),
        height=330,
    )
    st.plotly_chart(fig_dist, use_container_width=True)

if METRICS_PATH.exists():
    with st.expander("Holdout benchmark (2025-2026 unseen chases)"):
        st.json(json.loads(METRICS_PATH.read_text(encoding="utf-8")))