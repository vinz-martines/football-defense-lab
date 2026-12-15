"""Convert Apify FotMob exports to canonical Parquet files.

    python scripts/build_fotmob_dataset.py data/raw/fotmob_*.json

Writes data/processed/fotmob_shots.parquet and fotmob_matches.parquet (git-ignored), and
prints three data-quality checks: goals implied by the shots vs the official score, shot
count and xG vs the match's own team statistics.
"""

from __future__ import annotations

import sys
from pathlib import Path

from defense_lab.fotmob_apify import check_against_team_stats, read_records, to_canonical
from defense_lab.schema import check_goal_reconciliation

OUT = Path(__file__).resolve().parents[1] / "data" / "processed"


def main(paths: list[str]) -> None:
    records = read_records(*paths)
    shots, matches = to_canonical(records)
    bad_goals = check_goal_reconciliation(shots, matches)
    stats = check_against_team_stats(records, shots)
    print(f"records read: {len(records)} | matches kept: {len(matches)} | shots: {len(shots):,}")
    print(f"seasons: {sorted(matches['season'].unique())} | "
          f"dates {matches['date'].min():%Y-%m-%d} .. {matches['date'].max():%Y-%m-%d}")
    print(f"matches where shot-goals != official score: {len(bad_goals)}")
    print(f"matches where shot count / xG disagree with team stats: {int(stats['flag'].sum())}")
    if len(bad_goals):
        print(bad_goals.head())
        sys.exit("goal reconciliation failed")
    if stats["flag"].any():
        print(stats[stats["flag"]].head(10).to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    shots.to_parquet(OUT / "fotmob_shots.parquet", index=False)
    matches.to_parquet(OUT / "fotmob_matches.parquet", index=False)
    print("written to", OUT)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
