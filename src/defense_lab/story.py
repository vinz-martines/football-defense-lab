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

    a, b = season_label(season_from), season_label(season_to)
    direction = "more" if d["pct_change"] > 0 else "fewer"
    lines = [(
        f"{team} conceded {d['ga_pm_from']:.2f} goals per match in {a} and "
        f"{d['ga_pm_to']:.2f} in {b} ({d['pct_change']:+.0%}, i.e. {direction} goals)."
    )]
    lines.append(
        f"Shots conceded: x{np.exp(d['volume']):.2f}. Quality of those shots (xG per shot): "
        f"x{np.exp(d['quality']):.2f}. Goals conceded relative to their xG: "
        f"x{np.exp(d['conversion']):.2f}. The three multiply to x{np.exp(d['total_log_change']):.2f}."
    )
    biggest = max(TERMS, key=lambda k: abs(d[k]))
    names = {"volume": "the number of shots conceded", "quality": "the quality of the shots conceded",
             "conversion": "goals conceded relative to xG"}
    lines.append(f"The largest single term is {names[biggest]}.")
    if abs(d["z_conversion"]) < Z_NOISE:
        lines.append(
            f"The conversion term is within ordinary noise (z = {d['z_conversion']:+.1f}), so it "
            "should not be read as a goalkeeper or finishing story."
        )
    else:
        lines.append(
            f"The conversion term is large relative to noise (z = {d['z_conversion']:+.1f}); "
            "that points to goalkeeping, finishing, luck or own goals rather than to the "
            "chances conceded."
        )
    p = d["percentiles"]["total_log_change"]
    lines.append(
        f"Compared with {d['n_context']} team changes between consecutive seasons in this "
        f"data, this change is larger than {p:.0f}% of them."
    )
    d["lines"] = lines
    return d
