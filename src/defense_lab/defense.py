"""Team-season defensive table and the volume / quality / conversion decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd


def team_season_defense(shots: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """One row per (season, team) with defensive totals and per-match rates.

    ``goals_against`` comes from the official score (own goals included). Shot-based columns
    exclude own goals, which are not shots: ``shots_against``, ``xga`` (sum of the xG of the
    shots conceded) and their penalty-free versions.
    """
    home = matches.assign(team=matches["home_team"], goals_against=matches["away_goals"],
                          goals_for=matches["home_goals"])
    away = matches.assign(team=matches["away_team"], goals_against=matches["home_goals"],
                          goals_for=matches["away_goals"])
    long = pd.concat([home, away])[
        ["match_id", "season", "team", "goals_against", "goals_for"]
    ]

    real = shots[shots["outcome"] != "own_goal"]
    pen = real["situation"] == "penalty"
    per_match = pd.DataFrame({
        "shots_against": real.groupby(["match_id", "opponent"]).size(),
        "xga": real.groupby(["match_id", "opponent"])["xg"].sum(),
        "penalties_against": real[pen].groupby(["match_id", "opponent"]).size(),
        "xga_np": real[~pen].groupby(["match_id", "opponent"])["xg"].sum(),
    }).rename_axis(["match_id", "team"]).reset_index()

    long = long.merge(per_match, on=["match_id", "team"], how="left").fillna(
        {"shots_against": 0, "xga": 0.0, "penalties_against": 0, "xga_np": 0.0}
    )
    table = long.groupby(["season", "team"], as_index=False).agg(
        matches=("match_id", "nunique"),
        goals_against=("goals_against", "sum"),
        goals_for=("goals_for", "sum"),
        shots_against=("shots_against", "sum"),
        xga=("xga", "sum"),
        penalties_against=("penalties_against", "sum"),
        xga_np=("xga_np", "sum"),
    )
    table["ga_pm"] = table["goals_against"] / table["matches"]
    table["xga_pm"] = table["xga"] / table["matches"]
    table["sa_pm"] = table["shots_against"] / table["matches"]
    table["xg_per_shot_against"] = table["xga"] / table["shots_against"]
    return table


def decompose_change(table: pd.DataFrame, team: str, season_from: int, season_to: int) -> dict:
    """Explain the change in goals conceded per match between two seasons.

    Exact identity per match:  GA = shots x (xG / shot) x (GA / xGA).
    In logs the change is the sum of three terms:
      volume      - more or fewer shots conceded
      quality     - better or worse shots conceded (xG per shot)
      conversion  - goals conceded relative to xG (goalkeeper, finishing, luck, own goals)
    ``conversion_se`` is a rough Poisson standard error of the conversion change,
    sqrt(1/GA_from + 1/GA_to): it says how large the conversion term must be before it
    stands out from pure noise. It is an approximation, not an exact interval.
    """
    t = table.set_index(["season", "team"])
    a, b = t.loc[(season_from, team)], t.loc[(season_to, team)]

    def terms(r: pd.Series) -> tuple[float, float, float]:
        return (np.log(r["sa_pm"]), np.log(r["xg_per_shot_against"]),
                np.log(r["goals_against"] / r["xga"]))

    va, qa, ca = terms(a)
    vb, qb, cb = terms(b)
    out = {
        "team": team, "from": season_from, "to": season_to,
        "ga_pm_from": a["ga_pm"], "ga_pm_to": b["ga_pm"],
        "volume": vb - va, "quality": qb - qa, "conversion": cb - ca,
        "total_log_change": np.log(b["ga_pm"] / a["ga_pm"]),
        "conversion_se": float(np.sqrt(1 / a["goals_against"] + 1 / b["goals_against"])),
    }
    out["pct_change"] = float(np.expm1(out["total_log_change"]))
    return out
