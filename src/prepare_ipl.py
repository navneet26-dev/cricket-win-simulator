"""Convert IPL matches + deliveries CSVs into 2nd-innings chase rows."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def prepare_chase_dataset(matches_path: Path, deliveries_path: Path) -> pd.DataFrame:
    matches = pd.read_csv(matches_path)
    deliveries = pd.read_csv(deliveries_path)

    # Drop no-result, ties, and super-over edge cases so chase labels stay clean
    valid_matches = matches[
        matches["result_type"].isin(["runs", "wickets"]) & matches["winner"].notna()
    ].copy()
    valid_ids = set(valid_matches["match_id"].unique())

    deliv = deliveries[
        deliveries["match_id"].isin(valid_ids) & deliveries["innings"].isin([1, 2])
    ].copy()
    deliv = deliv.sort_values(["match_id", "innings", "over", "ball"])

    inn1_totals = (
        deliv[deliv["innings"] == 1]
        .groupby("match_id", as_index=False)["runs_total"]
        .sum()
        .rename(columns={"runs_total": "first_inn_runs"})
    )
    inn1_totals["target"] = inn1_totals["first_inn_runs"] + 1

    chase = deliv[deliv["innings"] == 2].copy()
    chase = chase.merge(
        valid_matches[["match_id", "season", "date", "venue", "winner"]],
        on="match_id",
        how="inner",
    )
    chase = chase.merge(inn1_totals[["match_id", "target"]], on="match_id", how="inner")

    chase["runs_scored_so_far"] = chase.groupby("match_id")["runs_total"].cumsum()
    chase["wickets_fallen"] = chase.groupby("match_id")["wicket"].cumsum().clip(upper=10)
    chase["chase_won"] = (chase["batting_team"] == chase["winner"]).astype(int)

    cols = [
        "match_id",
        "season",
        "date",
        "venue",
        "over",
        "ball",
        "target",
        "runs_scored_so_far",
        "wickets_fallen",
        "chase_won",
    ]
    return chase[cols].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matches", type=Path, default=Path("data/raw/ipl_matches_clean.csv"))
    parser.add_argument("--deliveries", type=Path, default=Path("data/raw/ipl_deliveries_clean.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/chase_deliveries.csv"))
    args = parser.parse_args()

    df = prepare_chase_dataset(args.matches, args.deliveries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows across {df['match_id'].nunique()} matches -> {args.out}")


if __name__ == "__main__":
    main()