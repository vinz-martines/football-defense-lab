"""Tools the assistant may call. Each returns plain JSON-serialisable data, never raises.

Errors are returned as ``{"error": ...}`` with enough detail for the model to recover (for
example the list of valid team names), because a small model that crashes on a typo is of no use.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

from ..forecast import forecast_next
from ..story import all_changes, explain, season_label

MIN_MATCHES = 30  # a season with fewer matches is partial and is not used anywhere

ALIASES = {
    "internazionale": "Inter",
    "juve": "Juventus",
    "hellas verona": "Verona",
    "milan": "AC Milan",
}

CAVEAT = (
    "A statistical tendency from past seasons, not a prediction: it knows nothing about "
    "transfers, coaches or injuries."
)


def usable(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["matches"] >= MIN_MATCHES]


def parse_season(value: Any) -> int | None:
    """'2023/24', '2023-24', '2023' or 2023 -> 2023 (the year the season starts)."""
    m = re.fullmatch(r"\s*(\d{4})\s*(?:[/\-]\s*(\d{2}|\d{4}))?\s*", str(value))
    if not m:
        return None
    start = int(m.group(1))
    if m.group(2) is not None:
        end = int(m.group(2)[-2:])
        if end != (start + 1) % 100:
            return None
    return start


def resolve_team(table: pd.DataFrame, name: Any) -> str | None:
    """Exact (case-insensitive) match, a few aliases, then a unique substring match."""
    teams = sorted(table["team"].unique())
    key = str(name).strip().lower()
    key = ALIASES.get(key, key).lower()
    exact = [t for t in teams if t.lower() == key]
    if exact:
        return exact[0]
    partial = [t for t in teams if key and key in t.lower()]
    return partial[0] if len(partial) == 1 else None


def _seasons(table: pd.DataFrame) -> list[str]:
    return [season_label(int(s)) for s in sorted(usable(table)["season"].unique())]


def _bad_team(table: pd.DataFrame, name: Any) -> dict:
    return {"error": f"Unknown team '{name}'.", "valid_teams": sorted(table["team"].unique())}


def _bad_season(table: pd.DataFrame, value: Any) -> dict:
    return {"error": f"Season '{value}' is not available (use a label such as '2023/24').",
            "valid_seasons": _seasons(table)}


def _check(table: pd.DataFrame, team: Any, *seasons: Any) -> tuple[str, list[int]] | dict:
    resolved = resolve_team(table, team)
    if resolved is None:
        return _bad_team(table, team)
    years = []
    have = set(zip(usable(table)["season"], usable(table)["team"], strict=True))
    for s in seasons:
        y = parse_season(s)
        if y is None or (y, resolved) not in have:
            return _bad_season(table, s) | {"team": resolved}
        years.append(y)
    return resolved, years


def _clean(x: Any, digits: int = 3) -> Any:
    if isinstance(x, float | np.floating):
        return None if math.isnan(x) else round(float(x), digits)
    if isinstance(x, np.integer):
        return int(x)
    return x


def list_teams(table: pd.DataFrame) -> dict:
    return {"teams": sorted(table["team"].unique()), "seasons": _seasons(table),
            "note": "Serie A only; goals conceded per match; Understat xG."}


def team_season(table: pd.DataFrame, team: str, season: str) -> dict:
    checked = _check(table, team, season)
    if isinstance(checked, dict):
        return checked
    team, (year,) = checked
    r = table[(table["team"] == team) & (table["season"] == year)].iloc[0]
    return {
        "team": team, "season": season_label(year), "matches": int(r["matches"]),
        "goals_conceded": int(r["goals_against"]), "xg_conceded": _clean(r["xga"], 1),
        "goals_conceded_per_match": _clean(r["ga_pm"], 2),
        "xg_conceded_per_match": _clean(r["xga_pm"], 2),
        "shots_conceded_per_match": _clean(r["sa_pm"], 1),
        "xg_per_shot_conceded": _clean(r["xg_per_shot_against"], 3),
    }


def explain_change(table: pd.DataFrame, team: str, season_from: str, season_to: str) -> dict:
    checked = _check(table, team, season_from, season_to)
    if isinstance(checked, dict):
        return checked
    team, (a, b) = checked
    if b != a + 1:
        return {"error": "The two seasons must be consecutive, for example 2022/23 and 2023/24."}
    d = explain(usable(table), team, a, b)
    return {
        "team": team, "from": season_label(a), "to": season_label(b),
        "goals_conceded_per_match_from": _clean(d["ga_pm_from"], 2),
        "goals_conceded_per_match_to": _clean(d["ga_pm_to"], 2),
        "factor_shot_volume": _clean(float(np.exp(d["volume"])), 2),
        "factor_shot_quality": _clean(float(np.exp(d["quality"])), 2),
        "factor_conversion": _clean(float(np.exp(d["conversion"])), 2),
        "z_conversion": _clean(d["z_conversion"], 1),
        "explanation": d["lines"],
    }


def forecast(table: pd.DataFrame, team: str, season: str) -> dict:
    checked = _check(table, team, season)
    if isinstance(checked, dict):
        return checked
    team, (year,) = checked
    f = forecast_next(usable(table), team, year)
    return {
        "team": team, "based_on_season": season_label(year),
        "forecast_for_season": season_label(year + 1),
        "expected_goals_conceded_per_match": _clean(f["pred"], 2),
        "rough_range": [_clean(f["low"], 2), _clean(f["high"], 2)],
        "actual_goals_conceded_per_match": _clean(f["actual"], 2),
        "actual_available": not math.isnan(f["actual"]),
        "caveat": CAVEAT,
    }


def largest_changes(table: pd.DataFrame, direction: str = "worse", n: int = 5) -> dict:
    if direction not in ("worse", "better"):
        return {"error": "direction must be 'worse' or 'better'."}
    n = max(1, min(int(n), 10))
    ch = all_changes(usable(table)).sort_values("total_log_change", ascending=direction == "better")
    rows = [{"team": r["team"], "from": season_label(int(r["from"])),
             "to": season_label(int(r["to"])),
             "goals_conceded_per_match_from": _clean(r["ga_pm_from"], 2),
             "goals_conceded_per_match_to": _clean(r["ga_pm_to"], 2),
             "pct_change": _clean(100 * r["pct_change"], 0)} for _, r in ch.head(n).iterrows()]
    return {"direction": direction, "changes": rows,
            "note": "Each team is compared with its own previous season."}


def _spec(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


_TEAM = {"type": "string", "description": "Team name, e.g. 'Inter' or 'AC Milan'."}
_SEASON = {"type": "string", "description": "Season label such as '2023/24'."}

TOOL_SPECS = [
    _spec("list_teams", "List the teams and seasons available in the data.", {}, []),
    _spec("team_season",
          "Goals, expected goals and shots conceded by one team in one season.",
          {"team": _TEAM, "season": _SEASON}, ["team", "season"]),
    _spec("explain_change",
          "Explain why a team's goals conceded per match changed between two consecutive "
          "seasons: shot volume, shot quality and conversion, with a noise check (z).",
          {"team": _TEAM, "season_from": _SEASON, "season_to": _SEASON},
          ["team", "season_from", "season_to"]),
    _spec("forecast",
          "Expected goals conceded per match in the season after the given one, with a rough "
          "range. A tendency, not a prediction.",
          {"team": _TEAM, "season": {**_SEASON, "description": "The last season observed."}},
          ["team", "season"]),
    _spec("largest_changes",
          "The biggest deteriorations ('worse') or improvements ('better') in goals conceded, "
          "each team against its own previous season.",
          {"direction": {"type": "string", "enum": ["worse", "better"]},
           "n": {"type": "integer", "description": "How many to return (1-10)."}},
          ["direction"]),
]

_TOOLS = {"list_teams": list_teams, "team_season": team_season,
          "explain_change": explain_change, "forecast": forecast,
          "largest_changes": largest_changes}


def dispatch(table: pd.DataFrame, name: str, arguments: dict | None) -> dict:
    """Run a tool by name. Unknown tools and bad arguments come back as errors."""
    if name not in _TOOLS:
        return {"error": f"Unknown tool '{name}'.", "valid_tools": sorted(_TOOLS)}
    try:
        return _TOOLS[name](table, **(arguments or {}))
    except TypeError as exc:
        return {"error": f"Bad arguments for {name}: {exc}"}
