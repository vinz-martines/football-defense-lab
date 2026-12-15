"""Export the team-season defensive table (aggregates only) for the Streamlit app.

    python scripts/export_team_table.py

Reads data/processed/{shots,matches}.parquet and writes app/data/team_season_defense.csv:
one row per team and season, no shot-level data.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from defense_lab.defense import team_season_defense

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    shots = pd.read_parquet(ROOT / "data" / "processed" / "shots.parquet")
    matches = pd.read_parquet(ROOT / "data" / "processed" / "matches.parquet")
    table = team_season_defense(shots, matches)
    out = ROOT / "app" / "data"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "team_season_defense.csv", index=False)
    print(f"wrote {len(table)} rows to {out / 'team_season_defense.csv'}")


if __name__ == "__main__":
    main()
