"""Minimal FotMob client: fetch one match and extract its shotmap.

FotMob has no official API. Two access paths are tried, in order:
1. the public match page, parsing the embedded ``__NEXT_DATA__`` JSON;
2. the ``/api/matchDetails`` JSON endpoint.
Either can change without notice, so every function fails loudly instead of guessing.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.DOTALL
)
SHOT_COLUMNS = [
    "id", "min", "playerName", "teamId", "eventType", "situation", "shotType",
    "isOwnGoal", "expectedGoals", "expectedGoalsOnTarget", "x", "y",
]


class FotMobError(RuntimeError):
    """Raised when FotMob returns something we cannot interpret."""


def _find_key(obj: Any, key: str) -> Any:
    """Depth-first search for the first occurrence of ``key`` in nested JSON."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_key(item, key)
            if found is not None:
                return found
    return None


def fetch_match_page(match_id: int, session: requests.Session | None = None) -> dict:
    """Fetch the match page and return the embedded JSON payload."""
    s = session or requests.Session()
    resp = s.get(f"https://www.fotmob.com/match/{match_id}", headers=HEADERS, timeout=30)
    resp.raise_for_status()
    m = NEXT_DATA_RE.search(resp.text)
    if not m:
        raise FotMobError("__NEXT_DATA__ not found in match page (page format changed?)")
    return json.loads(m.group(1))


def fetch_match_api(match_id: int, session: requests.Session | None = None) -> dict:
    """Fetch the JSON endpoint used by the FotMob site."""
    s = session or requests.Session()
    resp = s.get(
        "https://www.fotmob.com/api/matchDetails",
        params={"matchId": match_id},
        headers=HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def extract_shots(payload: dict) -> pd.DataFrame:
    """Return one row per shot from a FotMob payload (either access path)."""
    shotmap = _find_key(payload, "shotmap")
    if not shotmap:
        raise FotMobError("no 'shotmap' in payload (match not played, or format changed)")
    shots = shotmap["shots"] if isinstance(shotmap, dict) else shotmap
    df = pd.DataFrame(shots)
    for col in SHOT_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[SHOT_COLUMNS]
