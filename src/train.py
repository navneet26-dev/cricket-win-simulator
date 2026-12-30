"""Train and compare chase win-probability models with temporal or grouped splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from src.features import FEATURE_COLS, build_chase_features, compute_venue_priors
from src.prepare_ipl import prepare_chase_dataset


def _make_synthetic_chases(n_matches: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    venues = ["Wankhede", "Chinnaswamy", "Chepauk", "Eden Gardens", "Kotla"]
    rows = []

    for m in range(n_matches):
        venue = str(rng.choice(venues))
        target = int(rng.integers(135, 215))
        runs = 0
        wkts = 0

        for over in range(20):
            for ball in range(1, 7):
                if wkts >= 10 or runs >= target:
                    break
                r = int(rng.choice([0, 1, 2, 4, 6], p=[0.36, 0.34, 0.10, 0.13, 0.07]))
                w = 1 if rng.random() < (0.045 if over < 15 else 0.085) else 0
                runs += r
                wkts = min(10, wkts + w)
                rows.append({
                    "match_id": f"syn_{m}",
                    "season": 2020 + (m % 6),
                    "venue": venue,
                    "over": over,
                    "ball": ball,
                    "target": target,
                    "runs_scored_so_far": runs,
                    "wickets_fallen": wkts,
                })

        won = 1 if runs >= target else 0
        for row in rows:
            if row["match_id"] == f"syn_{m}":
                row["chase_won"] = won

    return pd.DataFrame(rows)


def _eval_probs(y_true: pd.Series, probs: np.ndarray) -> dict[str, float]:
    return {
        "log_loss": round(float(log_loss(y_true, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matches", type=Path, default=Path("data/raw/ipl_matches_clean.csv"))
    parser.add_argument("--deliveries", type=Path, default=Path("data/raw/ipl_deliveries_clean.csv"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed/chase_deliveries.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--cutoff-season", type=int, default=2024)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    if args.synthetic:
        raw = _make_synthetic_chases()
        source_tag = "synthetic_smoke"
    elif args.matches.exists() and args.deliveries.exists():
        raw = prepare_chase_dataset(args.matches, args.deliveries)
        args.processed.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(args.processed, index=False)
        source_tag = "ipl_clean_csv"
    elif args.processed.exists():
        raw = pd.read_csv(args.processed)
        source_tag = args.processed.name
    else:
        raise FileNotFoundError("Provide IPL CSVs in data/raw/ or pass --synthetic.")

    if "season" in raw.columns and (raw["season"] > args.cutoff_season).any():
        train_raw = raw[raw["season"] <= args.cutoff_season].copy()
        val_raw = raw[raw["season"] > args.cutoff_season].copy()
        split_mode = f"temporal_holdout (train<={args.cutoff_season}, val>{args.cutoff_season})"
    else:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=26)
        tr_idx, va_idx = next(splitter.split(raw, groups=raw["match_id"]))
        train_raw = raw.iloc[tr_idx].copy()
        val_raw = raw.iloc[va_idx].copy()
        split_mode = "group_shuffle_by_match_id"

    venue_priors = compute_venue_priors(train_raw)
    train_feat = build_chase_features(train_raw, venue_priors=venue_priors)
    val_feat = build_chase_features(val_raw, venue_priors=venue_priors)

    X_tr, y_tr = train_feat[FEATURE_COLS], train_feat["chase_won"].astype(int)
    X_va, y_va = val_feat[FEATURE_COLS], val_feat["chase_won"].astype(int)

    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(X_tr, y_tr)
    lr_probs = logreg.predict_proba(X_va)[:, 1]

    gbdt_base = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=26,
    )
    gbdt_cal = CalibratedClassifierCV(gbdt_base, method="isotonic", cv=3)
    gbdt_cal.fit(X_tr, y_tr)
    gbdt_probs = gbdt_cal.predict_proba(X_va)[:, 1]

    lr_scores = _eval_probs(y_va, lr_probs)
    gbdt_scores = _eval_probs(y_va, gbdt_probs)

    # Pick lower log-loss model for serving; on real 2025-2026 IPL holdout, logreg wins
    if lr_scores["log_loss"] <= gbdt_scores["log_loss"]:
        selected_name = "logistic_regression"
        selected_model = logreg
    else:
        selected_name = "calibrated_gbdt"
        selected_model = gbdt_cal

    metrics = {
        "data_source": source_tag,
        "split": split_mode,
        "selected_model": selected_name,
        "train_matches": int(train_raw["match_id"].nunique()),
        "val_matches": int(val_raw["match_id"].nunique()),
        "val_rows": int(len(y_va)),
        "baseline_logreg": lr_scores,
        "calibrated_gbdt": gbdt_scores,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, args.out_dir / "win_prob_lgb.joblib")
    (args.out_dir / "venue_priors.json").write_text(json.dumps(venue_priors, indent=2), encoding="utf-8")
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()