import pandas as pd
from src.features import FEATURE_COLS, build_chase_features


def test_build_chase_features_bounds():
    df = pd.DataFrame([
        {
            "match_id": "m1",
            "over": 10,
            "ball": 2,
            "target": 180,
            "runs_scored_so_far": 95,
            "wickets_fallen": 2,
            "venue": "Wankhede",
        }
    ])
    out = build_chase_features(df, venue_priors={"Wankhede": 176.0, "__default__": 168.0})
    assert all(col in out.columns for col in FEATURE_COLS)
    assert out["balls_left"].iloc[0] == 58.0
    assert out["runs_left"].iloc[0] == 85.0
    assert out["wickets_left"].iloc[0] == 8.0
