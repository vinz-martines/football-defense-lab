"""Canonical tables used by every data source.

Any source adapter (Understat dump, FotMob, ...) must produce these two tables; the analysis
code reads nothing else.

Shots (one row per shot or own goal)
    match_id, shot_id, season (start year, 2025 = 2025/26), date, minute,
    team      -> team that took the shot (for an own goal: the team of the player who
                 scored it, i.e. the team that conceded)
    opponent  -> the other team
    is_home   -> ``team`` is the home side
    player, x, y (pitch coordinates, 0-1), xg, xgot (nullable), outcome, situation,
    shot_type, source

Matches (one row per match)
    match_id, season, date, home_team, away_team, home_goals, away_goals (official score)

Goals conceded by team T in a match are: shots with ``opponent == T`` and outcome ``goal``,
plus shots with ``team == T`` and outcome ``own_goal``.
"""

from __future__ import annotations

import pandas as pd

SHOT_COLUMNS = [
    "match_id", "shot_id", "season", "date", "minute", "team", "opponent", "is_home",
    "player", "x", "y", "xg", "xgot", "outcome", "situation", "shot_type", "source",
]
MATCH_COLUMNS = [
    "match_id", "season", "date", "home_team", "away_team", "home_goals", "away_goals",
]
OUTCOMES = {"goal", "saved", "blocked", "missed", "post", "own_goal"}
SITUATIONS = {"open_play", "corner", "set_piece", "direct_free_kick", "penalty"}


def validate_shots(shots: pd.DataFrame) -> None:
    """Raise ValueError if ``shots`` does not follow the canonical schema."""
    missing = [c for c in SHOT_COLUMNS if c not in shots.columns]
    if missing:
        raise ValueError(f"shots: missing columns {missing}")
    if shots["xg"].isna().any() or not shots["xg"].between(0, 1).all():
        raise ValueError("shots: xg must be present and within [0, 1]")
    bad = set(shots["outcome"]) - OUTCOMES
    if bad:
        raise ValueError(f"shots: unknown outcomes {sorted(bad)}")
    bad = set(shots["situation"]) - SITUATIONS
    if bad:
        raise ValueError(f"shots: unknown situations {sorted(bad)}")
    if (shots["team"] == shots["opponent"]).any():
        raise ValueError("shots: team equals opponent")
    if shots.duplicated(["match_id", "shot_id"]).any():
        raise ValueError("shots: duplicated (match_id, shot_id)")


def validate_matches(matches: pd.DataFrame) -> None:
    """Raise ValueError if ``matches`` does not follow the canonical schema."""
    missing = [c for c in MATCH_COLUMNS if c not in matches.columns]
    if missing:
        raise ValueError(f"matches: missing columns {missing}")
    if matches["match_id"].duplicated().any():
        raise ValueError("matches: duplicated match_id")
    if (matches["home_team"] == matches["away_team"]).any():
        raise ValueError("matches: home_team equals away_team")


def check_goal_reconciliation(shots: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Compare goals implied by shots with the official score, match by match.

    Returns the matches where they differ (empty frame = perfect reconciliation).
    """
    goal = shots["outcome"] == "goal"
    own = shots["outcome"] == "own_goal"
    home_for = (
        shots[goal & shots["is_home"]].groupby("match_id").size()
        .add(shots[own & ~shots["is_home"]].groupby("match_id").size(), fill_value=0)
    )
    away_for = (
        shots[goal & ~shots["is_home"]].groupby("match_id").size()
        .add(shots[own & shots["is_home"]].groupby("match_id").size(), fill_value=0)
    )
    m = matches.set_index("match_id")
    implied_home = home_for.reindex(m.index, fill_value=0)
    implied_away = away_for.reindex(m.index, fill_value=0)
    bad = (implied_home != m["home_goals"]) | (implied_away != m["away_goals"])
    return m[bad].reset_index()
