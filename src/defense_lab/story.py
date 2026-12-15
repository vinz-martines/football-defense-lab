"""Turn a defensive decomposition into a short, honest explanation.

The decomposition itself lives in :mod:`defense_lab.defense`. This module adds two things:
context (how unusual is this change compared with every other consecutive-season change in
the data?) and wording that does not over-claim.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .defense import decompose_change

TERMS = ("volume", "quality", "conversion")
Z_NOISE = 2.0   # |z| below this: the conversion change is within ordinary noise


def season_label(start_year: int) -> str:
    return f"{start_year}/{str(start_year + 1)[-2:]}"


def all_changes(table: pd.DataFrame, min_matches: int = 30) -> pd.DataFrame:
    """Decomposition of every team's change between consecutive seasons (both with enough games)."""
    t = table[table["matches"] >= min_matches]
    keys = set(zip(t["season"], t["team"], strict=True))
    rows = [
        decompose_change(table, team, season, season + 1)
        for season, team in sorted(keys)
        if (season + 1, team) in keys
    ]
    return pd.DataFrame(rows)


def _percentile(series: pd.Series, value: float) -> float:
    """Share (0-100) of all observed changes that are smaller than ``value``."""
    return float(100 * (series < value).mean())


def explain(table: pd.DataFrame, team: str, season_from: int, season_to: int,
            context: pd.DataFrame | None = None) -> dict:
    """Decomposition + context + plain-language lines for one team and one season pair."""
    d = decompose_change(table, team, season_from, season_to)
    context = all_changes(table) if context is None else context
    d["z_conversion"] = d["conversion"] / d["conversion_se"]
    d["percentiles"] = {k: _percentile(context[k], d[k]) for k in (*TERMS, "total_log_change")}
    d["n_context"] = len(context)

    t = table.set_index(["season", "team"])
    r0, r1 = t.loc[(season_from, team)], t.loc[(season_to, team)]
    a, b = season_label(season_from), season_label(season_to)
    lines = [
        (f"{team} {a} -> {b} (each season is compared with the same team's previous season): "
         f"goals conceded per match went from {d['ga_pm_from']:.2f} to {d['ga_pm_to']:.2f} "
         f"({d['pct_change']:+.0%})."),
        (f"Shots conceded per match: {r0['sa_pm']:.1f} -> {r1['sa_pm']:.1f} "
         f"(x{np.exp(d['volume']):.2f})."),
        (f"Quality of those shots, average xG per shot: {r0['xg_per_shot_against']:.3f} -> "
         f"{r1['xg_per_shot_against']:.3f} (x{np.exp(d['quality']):.2f})."),
        (f"Goals conceded per unit of xG conceded: {r0['goals_against'] / r0['xga']:.2f} -> "
         f"{r1['goals_against'] / r1['xga']:.2f} (x{np.exp(d['conversion']):.2f}). "
         "Above 1 means more goals than the shots deserved."),
        f"The three factors multiply to x{np.exp(d['total_log_change']):.2f}.",
    ]
    biggest = max(TERMS, key=lambda k: abs(d[k]))
    names = {"volume": "the number of shots conceded", "quality": "the quality of the shots conceded",
             "conversion": "goals conceded relative to xG"}
    lines.append(f"The factor that moved most is {names[biggest]}.")
    z = d["z_conversion"]
    if abs(z) < Z_NOISE:
        lines.append(
            f"Noise check: z = {z:+.1f}. The goals-versus-xG factor moved by about {abs(z):.1f} "
            "standard errors, which is what chance alone produces in a typical season (below 2). "
            "So it is not evidence of a goalkeeper or finishing change."
        )
    else:
        lines.append(
            f"Noise check: z = {z:+.1f}. The goals-versus-xG factor moved by about {abs(z):.1f} "
            "standard errors, more than chance alone usually produces (2 or more). That points "
            "to goalkeeping, finishing, luck or own goals rather than to the chances conceded."
        )
    p = d["percentiles"]["total_log_change"]
    if d["pct_change"] >= 0:
        lines.append(
            f"Ranking: a deterioration larger than {p:.0f} of 100 comparable changes "
            f"(a team against its own previous season, {d['n_context']} cases in the data)."
        )
    else:
        lines.append(
            f"Ranking: an improvement larger than {100 - p:.0f} of 100 comparable changes "
            f"(a team against its own previous season, {d['n_context']} cases in the data)."
        )
    d["lines"] = lines
    return d
