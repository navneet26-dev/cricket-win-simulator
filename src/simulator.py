"""What-if chase checks and Monte Carlo rollouts."""

from __future__ import annotations
import numpy as np
import pandas as pd
from src.features import FEATURE_COLS, build_chase_features


def predict_win_prob(model, state: dict, venue_priors: dict[str, float]) -> float:
    row = pd.DataFrame([{
        "match_id": "live",
        "over": state["over"],
        "ball": state["ball"],
        "target": state["target"],
        "runs_scored_so_far": state["runs_scored_so_far"],
        "wickets_fallen": state["wickets_fallen"],
        "venue": state.get("venue", "__default__"),
    }])
    feat = build_chase_features(row, venue_priors=venue_priors)
    prob = float(model.predict_proba(feat[FEATURE_COLS])[0, 1])
    return round(prob, 4)


def simulate_what_if(
    model,
    state: dict,
    venue_priors: dict[str, float],
    extra_balls: int = 12,
    extra_runs: int = 18,
    extra_wickets: int = 1,
    n_rollouts: int = 1000,
    seed: int = 26,
) -> dict:
    """Project win probability after a hypothetical burst, plus rough MC spread."""
    base_prob = predict_win_prob(model, state, venue_priors)

    total_balls_now = int(state["over"]) * 6 + int(state["ball"])
    next_balls = min(120, total_balls_now + max(1, extra_balls))
    next_state = {
        **state,
        "over": next_balls // 6,
        "ball": next_balls % 6,
        "runs_scored_so_far": state["runs_scored_so_far"] + extra_runs,
        "wickets_fallen": min(10, state["wickets_fallen"] + extra_wickets),
    }

    # Quick check for already-decided states
    if next_state["runs_scored_so_far"] >= next_state["target"]:
        scenario_prob = 1.0
    elif next_state["wickets_fallen"] >= 10 or next_balls >= 120:
        scenario_prob = 0.0
    else:
        scenario_prob = predict_win_prob(model, next_state, venue_priors)

    # Light Monte Carlo perturbation around scenario RRR/wickets to show uncertainty
    rng = np.random.default_rng(seed)
    balls_rem = max(1, 120 - next_balls)
    runs_rem = max(0, next_state["target"] - next_state["runs_scored_so_far"])
    wkts_rem = max(0, 10 - next_state["wickets_fallen"])

    # Draw noisy remaining run demands (approx T20 variance)
    expected_rate = 8.4 if balls_rem > 24 else 9.8
    noisy_runs_capable = rng.normal(
        loc=(balls_rem / 6.0) * expected_rate * (0.55 + 0.45 * wkts_rem / 10.0),
        scale=max(6.0, np.sqrt(balls_rem) * 2.2),
        size=n_rollouts,
    )
    mc_win_rate = float(np.mean(noisy_runs_capable >= runs_rem))
    blended = 0.65 * scenario_prob + 0.35 * mc_win_rate

    # Approximate 95% CI using Wilson-style clip around blended estimate
    se = np.sqrt(max(1e-4, blended * (1.0 - blended) / max(50, n_rollouts)))
    ci_low = round(float(np.clip(blended - 1.96 * se, 0.0, 1.0)), 4)
    ci_high = round(float(np.clip(blended + 1.96 * se, 0.0, 1.0)), 4)

    return {
        "base_win_prob": base_prob,
        "scenario_win_prob": round(scenario_prob, 4),
        "delta_win_prob": round(scenario_prob - base_prob, 4),
        "mc_blended_prob": round(blended, 4),
        "ci_95": [ci_low, ci_high],
    }


def find_turning_points(match_df: pd.DataFrame, prob_col: str = "win_prob", top_k: int = 3) -> list[dict]:
    """Return deliveries with the largest absolute swing in win probability."""
    if match_df.empty or prob_col not in match_df.columns:
        return []

    work = match_df.sort_values(["over", "ball"]).copy()
    prev = work[prob_col].shift(1).fillna(0.5)
    work["swing"] = work[prob_col] - prev
    work["abs_swing"] = work["swing"].abs()

    top = work.nlargest(top_k, "abs_swing")
    events = []
    for _, r in top.iterrows():
        events.append({
            "over": int(r["over"]),
            "ball": int(r["ball"]),
            "win_prob": round(float(r[prob_col]), 4),
            "swing": round(float(r["swing"]), 4),
        })
    return events
