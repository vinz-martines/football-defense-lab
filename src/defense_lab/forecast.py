"""Does shot quality conceded predict next season's goals conceded better than goals do?

Setup: for each team with two consecutive full seasons in the league, predict next season's
goals conceded per match from this season's numbers. All variables are expressed relative to
the league average of their own season, so league-wide scoring trends do not leak in.
Evaluation is leave-one-season-out: the model never sees the season it predicts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

MODELS: dict[str, list[str]] = {
    "league average (no team effect)": [],
    "goals conceded": ["ga_pm"],
    "xG conceded": ["xga_pm"],
    "goals + xG conceded": ["ga_pm", "xga_pm"],
    "shot volume + shot quality": ["sa_pm", "xg_per_shot_against"],
}


def build_pairs(table: pd.DataFrame, min_matches: int = 30) -> pd.DataFrame:
    """Consecutive-season (t, t+1) pairs with league-relative variables."""
    t = table[table["matches"] >= min_matches].copy()
    for col in ("ga_pm", "xga_pm", "sa_pm", "xg_per_shot_against"):
        t[col] = t[col] - t.groupby("season")[col].transform("mean")
    nxt = t[["season", "team", "ga_pm"]].rename(columns={"ga_pm": "ga_next"})
    nxt["season"] = nxt["season"] - 1
    pairs = t.merge(nxt, on=["season", "team"], how="inner")
    return pairs.rename(columns={"season": "season_t"}).reset_index(drop=True)


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if not cols:
        return np.zeros(len(test))
    x = np.column_stack([np.ones(len(train)), train[cols].to_numpy()])
    beta, *_ = np.linalg.lstsq(x, train["ga_next"].to_numpy(), rcond=None)
    return np.column_stack([np.ones(len(test)), test[cols].to_numpy()]) @ beta


def cross_validate(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-one-season-out errors. Returns (summary, per-pair squared errors)."""
    sq = pd.DataFrame({"team": pairs["team"], "season_t": pairs["season_t"]})
    for name, cols in MODELS.items():
        pred = np.empty(len(pairs))
        for s in pairs["season_t"].unique():
            test = pairs["season_t"] == s
            pred[test.to_numpy()] = _fit_predict(pairs[~test], pairs[test], cols)
        sq[name] = (pairs["ga_next"].to_numpy() - pred) ** 2
    summary = pd.DataFrame({
        "model": list(MODELS),
        "rmse": [float(np.sqrt(sq[m].mean())) for m in MODELS],
    })
    summary["rmse_vs_baseline_pct"] = 100 * (summary["rmse"] / summary["rmse"].iloc[0] - 1)
    return summary, sq


def paired_bootstrap(sq: pd.DataFrame, a: str, b: str, reps: int = 5000, seed: int = 7) -> dict:
    """Mean squared-error difference (a - b) with a team-clustered bootstrap interval."""
    rng = np.random.default_rng(seed)
    diff = (sq[a] - sq[b]).groupby(sq["team"]).agg(["sum", "count"])
    teams = len(diff)
    stats = np.empty(reps)
    for i in range(reps):
        pick = rng.integers(0, teams, teams)
        stats[i] = diff["sum"].to_numpy()[pick].sum() / diff["count"].to_numpy()[pick].sum()
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"mean_diff": float((sq[a] - sq[b]).mean()), "ci_low": float(lo), "ci_high": float(hi)}


def coefficients(pairs: pd.DataFrame) -> pd.DataFrame:
    """Full-sample OLS coefficients with team-clustered standard errors."""
    rows = []
    for name, cols in MODELS.items():
        if not cols:
            continue
        fit = sm.OLS(pairs["ga_next"], sm.add_constant(pairs[cols])).fit(
            cov_type="cluster", cov_kwds={"groups": pairs["team"]}
        )
        for c in cols:
            lo, hi = fit.conf_int().loc[c]
            rows.append({"model": name, "term": c, "coef": fit.params[c], "ci_low": lo,
                         "ci_high": hi, "r2": fit.rsquared, "n": int(fit.nobs)})
    return pd.DataFrame(rows)


def fit_persistence(pairs: pd.DataFrame, col: str = "xga_pm") -> dict:
    """Fit next season's league-relative goals conceded on this season's league-relative xG."""
    x = np.column_stack([np.ones(len(pairs)), pairs[col].to_numpy()])
    y = pairs["ga_next"].to_numpy()
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    dof = max(len(pairs) - 2, 1)
    return {"intercept": float(beta[0]), "slope": float(beta[1]),
            "resid_sd": float(np.sqrt((resid**2).sum() / dof)), "n": len(pairs)}


def forecast_next(table: pd.DataFrame, team: str, season: int, min_matches: int = 30) -> dict:
    """Expected goals conceded per match in ``season + 1`` for ``team``.

    The persistence fit never sees the (season, season + 1) transition it is asked about
    (leave-one-season-out), so a forecast of a past season is an honest backtest. The league
    average of ``season`` stands in for the unknown league average of the next season.
    ``low`` / ``high`` are +/- 1.96 residual standard deviations: an approximation that
    assumes roughly normal, constant-variance errors.
    """
    pairs = build_pairs(table, min_matches)
    fit = fit_persistence(pairs[pairs["season_t"] != season])
    rows = table[(table["season"] == season) & (table["matches"] >= min_matches)]
    row = rows[rows["team"] == team].iloc[0]
    league_ga, league_xga = rows["ga_pm"].mean(), rows["xga_pm"].mean()
    pred = league_ga + fit["intercept"] + fit["slope"] * (row["xga_pm"] - league_xga)
    nxt = table[(table["season"] == season + 1) & (table["team"] == team)
                & (table["matches"] >= min_matches)]
    return {
        "team": team, "season": season, "league_ga": float(league_ga),
        "xga_pm": float(row["xga_pm"]), "league_xga": float(league_xga),
        "ga_pm": float(row["ga_pm"]), "pred": float(pred),
        "low": float(pred - 1.96 * fit["resid_sd"]), "high": float(pred + 1.96 * fit["resid_sd"]),
        "actual": float(nxt["ga_pm"].iloc[0]) if len(nxt) else float("nan"),
        "slope": fit["slope"], "resid_sd": fit["resid_sd"], "n_pairs": fit["n"],
    }
