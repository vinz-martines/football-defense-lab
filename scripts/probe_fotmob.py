"""Probe FotMob for ONE match and report what we get. Usage:

    python scripts/probe_fotmob.py <match_id>

Find a match id in the URL of a match page: https://www.fotmob.com/match/<match_id>/...
Raw JSON is saved under data/raw/ (git-ignored).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import requests

from defense_lab.fotmob import FotMobError, extract_shots, fetch_match_api, fetch_match_page

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main(match_id: int) -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    for name, fn in [("page", fetch_match_page), ("api", fetch_match_api)]:
        print(f"\n--- trying '{name}' ---")
        try:
            payload = fn(match_id, session)
            (RAW / f"{match_id}_{name}.json").write_text(json.dumps(payload)[:5_000_000])
            shots = extract_shots(payload)
        except (requests.RequestException, FotMobError, ValueError) as exc:
            print(f"FAILED: {type(exc).__name__}: {exc}")
            continue
        print(f"OK: {len(shots)} shots")
        print(shots.head(8).to_string())
        print("\nxG total:", round(shots["expectedGoals"].astype(float).sum(), 2))
        return 0
    print("\nBoth paths failed: send me the messages above.")
    return 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(int(sys.argv[1])))
