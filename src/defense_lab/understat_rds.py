"""Adapter: Understat shot dump (``Serie_A_shot_data.rds`` from worldfootballR_data).

The dump is Understat data, collected and redistributed by the ``worldfootballR`` project.
It is NOT committed to this repository. Coverage ends where the maintainers' scheduled
update stopped (check ``shots['date'].max()`` before trusting recent seasons).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schema import MATCH_COLUMNS, SHOT_COLUMNS, validate_matches, validate_shots

OUTCOME_MAP = {
    "Goal": "goal", "SavedShot": "saved", "BlockedShot": "blocked",
    "MissedShots": "missed", "ShotOnPost": "post", "OwnGoal": "own_goal",
}
SITUATION_MAP = {
    "OpenPlay": "open_play", "FromCorner": "corner", "SetPiece": "set_piece",
    "DirectFreekick": "direct_free_kick", "Penalty": "penalty",
}
SHOT_TYPE_MAP = {
    "Head": "head", "RightFoot": "right_foot", "LeftFoot": "left_foot",
    "OtherBodyPart": "other",
}
TEAM_ALIASES = {"Parma Calcio 1913": "Parma", "SPAL 2013": "SPAL"}


def read_rds(path: str | Path) -> pd.DataFrame:
    """Read the .rds file into a DataFrame (needs ``pyreadr``)."""
    import pyreadr

    result = pyreadr.read_r(str(path))
    return result[None]


def _map_strict(series: pd.Series, mapping: dict[str, str], what: str) -> pd.Series:
    unknown = set(series.dropna()) - set(mapping)
    if unknown:
        raise ValueError(f"unknown {what} values in source: {sorted(unknown)}")
    return series.map(mapping)


def to_canonical(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert the raw dump to the canonical (shots, matches) tables."""
    df = raw.copy()
    # The side of the shooter lives in `h_a` up to 2021 and in `home_away` afterwards.
    side = df["h_a"].fillna(df["home_away"])
    if side.isna().any() or not set(side) <= {"h", "a"}:
        raise ValueError("cannot determine the shooter's side for every row")
    for col in ("home_team", "away_team"):
        df[col] = df[col].replace(TEAM_ALIASES)

    is_home = side == "h"
    shots = pd.DataFrame({
        "match_id": df["match_id"].astype("int64"),
        "shot_id": df["id"].astype("int64"),
        "season": df["season"].astype("int64"),
        "date": pd.to_datetime(df["date"]),
        "minute": df["minute"].astype("int64"),
        "team": df["home_team"].where(is_home, df["away_team"]),
        "opponent": df["away_team"].where(is_home, df["home_team"]),
        "is_home": is_home,
        "player": df["player"],
        "x": df["X"].astype(float),
        "y": df["Y"].astype(float),
        "xg": df["xG"].astype(float),
        "xgot": float("nan"),
        "outcome": _map_strict(df["result"], OUTCOME_MAP, "result"),
        "situation": _map_strict(df["situation"], SITUATION_MAP, "situation"),
        "shot_type": _map_strict(df["shotType"], SHOT_TYPE_MAP, "shotType"),
        "source": "understat_rds",
    })[SHOT_COLUMNS]

    cols = ["match_id", "season", "date", "home_team", "away_team", "home_goals", "away_goals"]
    matches = df[cols].drop_duplicates("match_id").copy()
    if df.groupby("match_id")[["home_team", "away_team", "home_goals", "away_goals"]].nunique().gt(1).any().any():
        raise ValueError("inconsistent match info across rows of the same match")
    matches["match_id"] = matches["match_id"].astype("int64")
    matches["season"] = matches["season"].astype("int64")
    matches["date"] = pd.to_datetime(matches["date"])
    matches["home_goals"] = matches["home_goals"].astype("int64")
    matches["away_goals"] = matches["away_goals"].astype("int64")
    matches = matches[MATCH_COLUMNS].reset_index(drop=True)

    validate_shots(shots)
    validate_matches(matches)
    return shots.reset_index(drop=True), matches
