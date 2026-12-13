"""Convert the Understat .rds dump to canonical Parquet files.

    python scripts/build_dataset.py data/raw/serie_a_shots.rds

Writes data/processed/shots.parquet and data/processed/matches.parquet (git-ignored) and
checks that goals implied by the shots match the official scores.
"""

from __future__ import annotations

import sys
from pathlib import Path

from defense_lab.schema import check_goal_reconciliation
from defense_lab.understat_rds import read_rds, to_canonical

OUT = Path(__file__).resolve().parents[1] / "data" / "processed"


def main(rds_path: str) -> None:
    shots, matches = to_canonical(read_rds(rds_path))
    bad = check_goal_reconciliation(shots, matches)
    print(f"shots: {len(shots):,} | matches: {len(matches):,} | "
          f"seasons {shots['season'].min()}-{shots['season'].max()} | "
          f"last date {shots['date'].max():%Y-%m-%d}")
    print(f"matches where shot-goals != official score: {len(bad)}")
    if len(bad):
        print(bad.head())
        sys.exit("reconciliation failed")
    OUT.mkdir(parents=True, exist_ok=True)
    shots.to_parquet(OUT / "shots.parquet", index=False)
    matches.to_parquet(OUT / "matches.parquet", index=False)
    print("written to", OUT)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
