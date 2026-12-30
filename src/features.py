"""Feature prep for 2nd-innings T20/IPL chase win probability."""

from __future__ import annotations
import numpy as np
import pandas as pd

PHASE_MAP = {
    "powerplay": 0,
    "middle": 1,
    "death": 2,
}

FEATURE_COLS = [
    "runs_left",
    "balls_left",
    "wickets_left",
    "rrr",
    "crr",
    "rrr_minus_crr",
    "phase_code",
    "venue_par_runs",
    "pressure_index",
]


def _over_to_phase(over: float) -> int:
    # 0-indexed overs in raw feeds; clamp softly so edge cases don't blow up
    if over < 6:
        return PHASE_MAP["powerplay"]
    if over < 15:
        return PHASE_MAP["middle"]
    return PHASE_MAP["death"]


def compute_venue_priors(df: pd.DataFrame, default_par: float = 168.0) -> dict[str, float]:
    """Compute smoothed average 1st-innings/target totals per venue."""
    if "venue" not in df.columns or "target" not in df.columns:
        return {"__default__": float(default_par)}

    match_targets = df.groupby("match_id", as_index=False).agg(
        venue=("venue", "first"),
        target=("target", "first"),
    )
    stats = match_targets.groupby("venue")["target"].agg(["count", "mean"])

    priors: dict[str, float] = {}
    for venue, row in stats.iterrows():
        # m-estimate smoothing toward league par so rare grounds stay grounded
        n = float(row["count"])
        smoothed = (n * float(row["mean"]) + 10.0 * default_par) / (n + 10.0)
        priors[str(venue)] = round(smoothed, 2)

    priors["__default__"] = round(float(match_targets["target"].mean()), 2)
    return priors


def build_chase_features(
    df: pd.DataFrame,
    venue_priors: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build leakage-safe chase features from ball-by-ball 2nd innings rows.

    Expected columns:
      match_id, over, ball, target, runs_scored_so_far, wickets_fallen, venue
    Optional target for training:
      chase_won (0/1)
    """
    out = df.copy()
    priors = venue_priors or {"__default__": 168.0}
    default_par = float(priors.get("__default__", 168.0))

    balls_bowled = (out["over"].astype(float) * 6.0 + out["ball"].astype(float)).clip(lower=1.0, upper=120.0)
    out["balls_left"] = (120.0 - balls_bowled).clip(lower=0.0)
    out["runs_left"] = (out["target"].astype(float) - out["runs_scored_so_far"].astype(float)).clip(lower=0.0)
    out["wickets_left"] = (10.0 - out["wickets_fallen"].astype(float)).clip(lower=0.0, upper=10.0)

    overs_bowled = (balls_bowled / 6.0).clip(lower=1 / 6)
    overs_left = (out["balls_left"] / 6.0).clip(lower=1 / 6)

    out["crr"] = out["runs_scored_so_far"].astype(float) / overs_bowled
    out["rrr"] = np.where(
        out["balls_left"] > 0,
        (out["runs_left"] / overs_left).clip(upper=36.0),
        np.where(out["runs_left"] <= 0, 0.0, 36.0),
    )
    out["rrr_minus_crr"] = out["rrr"] - out["crr"]
    out["phase_code"] = out["over"].apply(lambda x: _over_to_phase(float(x)))

    if "venue" in out.columns:
        out["venue_par_runs"] = out["venue"].astype(str).map(priors).fillna(default_par)
    else:
        out["venue_par_runs"] = default_par

    # Higher when chasing fast with few wickets left; bounded to keep trees calm
    wicket_factor = (11.0 - out["wickets_left"]) / 10.0
    out["pressure_index"] = (out["rrr_minus_crr"].clip(-10.0, 20.0) * wicket_factor).round(4)

    return out
