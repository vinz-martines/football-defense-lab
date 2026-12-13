"""Run the persistence study on the processed dataset and write reports/.

    python scripts/build_dataset.py data/raw/serie_a_shots.rds
    python scripts/run_persistence_study.py

Only complete seasons are used (the dump covers 2014/15 - 2024/25; 2025/26 has 3 matchdays).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from defense_lab.defense import decompose_change, team_season_defense
from defense_lab.forecast import build_pairs, coefficients, cross_validate, paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
LAST_FULL_SEASON = 2024
INK, INK2, GRID, AXIS, BLUE, GREY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#c2c2c2"


def verdict(res: dict) -> str:
    lo, hi = res["ci_low"], res["ci_high"]
    return "distinguishable from noise" if lo > 0 or hi < 0 else "NOT distinguishable from noise"


def figure(summary: pd.DataFrame, pairs: pd.DataFrame, path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200,
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    s = summary.iloc[::-1].reset_index(drop=True)
    colors = [BLUE if m != "league average (no team effect)" else GREY for m in s["model"]]
    ax1.barh(s["model"], s["rmse"], color=colors, height=0.55)
    for i, v in enumerate(s["rmse"]):
        ax1.text(v + 0.004, i, f"{v:.3f}", va="center", color=INK, fontsize=9)
    ax1.set_xlim(0, summary["rmse"].max() * 1.15)
    ax1.set_xlabel("Error predicting next season's goals conceded per match (RMSE, lower is better)",
                   color=INK2, fontsize=8.5)
    ax1.set_title("A. Out-of-sample error by predictor", loc="left", fontsize=10.5, color=INK)

    ax2.scatter(pairs["xga_pm"], pairs["ga_next"], s=16, color=BLUE, alpha=0.75,
                edgecolor="white", linewidth=0.6)
    slope, icpt = np.polyfit(pairs["xga_pm"], pairs["ga_next"], 1)
    xs = np.linspace(pairs["xga_pm"].min(), pairs["xga_pm"].max(), 20)
    ax2.plot(xs, icpt + slope * xs, color=INK, linewidth=1.4)
    ax2.axhline(0, color=AXIS, linewidth=0.8)
    ax2.axvline(0, color=AXIS, linewidth=0.8)
    ax2.set_xlabel("xG conceded per match, season t (vs league average)", color=INK2, fontsize=8.5)
    ax2.set_ylabel("Goals conceded per match, season t+1\n(vs league average)", color=INK2,
                   fontsize=8.5)
    ax2.set_title(f"B. Each point is one team-season pair (n={len(pairs)})", loc="left",
                  fontsize=10.5, color=INK)
    for ax in (ax1, ax2):
        ax.grid(axis="x" if ax is ax1 else "both", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8.5)
    fig.suptitle("Serie A 2014/15 - 2024/25: what predicts next season's defence?", x=0.01,
                 ha="left", fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)


def biggest_jumps(table: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    t = table[(table["matches"] >= 30) & (table["season"] <= LAST_FULL_SEASON)]
    rows = []
    for (team,), g in t.groupby(["team"]):
        seasons = set(g["season"])
        for s in sorted(seasons):
            if s + 1 in seasons:
                d = decompose_change(table, team, s, s + 1)
                nxt = table[(table.season == s + 2) & (table.team == team) & (table.matches >= 30)]
                d["ga_pm_after"] = float(nxt["ga_pm"].iloc[0]) if len(nxt) else np.nan
                rows.append(d)
    out = pd.DataFrame(rows).sort_values("pct_change", ascending=False).head(n)
    def label(y: int) -> str:
        return f"{y}/{str((y + 1) % 100).zfill(2)}"

    out["season"] = out["from"].map(label) + " -> " + out["to"].map(label)
    return out


def main() -> None:
    shots = pd.read_parquet(ROOT / "data/processed/shots.parquet")
    matches = pd.read_parquet(ROOT / "data/processed/matches.parquet")
    table = team_season_defense(shots, matches)
    full = table[table["season"] <= LAST_FULL_SEASON]
    pairs = build_pairs(full)
    summary, sq = cross_validate(pairs)
    coefs = coefficients(pairs)
    cmp_xg_vs_ga = paired_bootstrap(sq, "goals conceded", "xG conceded")
    cmp_both_vs_ga = paired_bootstrap(sq, "goals + xG conceded", "goals conceded")
    jumps = biggest_jumps(table)

    summary.round(4).to_csv(ROOT / "reports/tables/cv_summary.csv", index=False)
    coefs.round(4).to_csv(ROOT / "reports/tables/coefficients.csv", index=False)
    jumps.drop(columns=["from", "to"]).round(4).to_csv(
        ROOT / "reports/tables/biggest_jumps.csv", index=False)
    figure(summary, pairs, ROOT / "reports/figures/persistence_cv.png")

    c = coefs.set_index(["model", "term"])
    both_ga = c.loc[("goals + xG conceded", "ga_pm")]
    both_xg = c.loc[("goals + xG conceded", "xga_pm")]
    only_ga = c.loc[("goals conceded", "ga_pm")]
    only_xg = c.loc[("xG conceded", "xga_pm")]

    def mdrow(r: pd.Series) -> str:
        return (f"| {r['team']} {r['season']} | {r['ga_pm_from']:.2f} -> {r['ga_pm_to']:.2f} "
                f"| x{np.exp(r['volume']):.2f} | x{np.exp(r['quality']):.2f} "
                f"| x{np.exp(r['conversion']):.2f} (z={r['conversion'] / r['conversion_se']:+.1f}) "
                f"| {r['ga_pm_after']:.2f} |" if pd.notna(r["ga_pm_after"]) else
                f"| {r['team']} {r['season']} | {r['ga_pm_from']:.2f} -> {r['ga_pm_to']:.2f} "
                f"| x{np.exp(r['volume']):.2f} | x{np.exp(r['quality']):.2f} "
                f"| x{np.exp(r['conversion']):.2f} (z={r['conversion'] / r['conversion_se']:+.1f}) "
                f"| n/a |")

    md = f"""# Does shot quality predict next season's defence?

Data: Understat shot-level xG for Serie A, 2014/15 - 2024/25 (via the `worldfootballR` data
dump; see README for coverage and provenance). {len(pairs)} team pairs of consecutive
seasons, {pairs['season_t'].nunique()} season transitions. Team-seasons with fewer than 30
matches are excluded. All variables are measured relative to the league average of their
own season. Evaluation is leave-one-season-out.

![cv](figures/persistence_cv.png)

## Result 1 - xG conceded vs goals conceded as predictors

{summary.rename(columns={"rmse_vs_baseline_pct": "vs baseline (%)"}).round({"rmse": 3, "vs baseline (%)": 1}).to_markdown(index=False)}

- xG conceded predicts next season's goals conceded slightly better than goals conceded
  (RMSE {summary.set_index('model').loc['xG conceded', 'rmse']:.3f} vs
  {summary.set_index('model').loc['goals conceded', 'rmse']:.3f}).
- Is that gap real? Mean squared-error difference (goals minus xG model):
  {cmp_xg_vs_ga['mean_diff']:+.4f}, 95% team-clustered bootstrap interval
  [{cmp_xg_vs_ga['ci_low']:+.4f}, {cmp_xg_vs_ga['ci_high']:+.4f}] -> **{verdict(cmp_xg_vs_ga)}**
  at this sample size.
- Adding xG to goals vs goals alone: {cmp_both_vs_ga['mean_diff']:+.4f}
  [{cmp_both_vs_ga['ci_low']:+.4f}, {cmp_both_vs_ga['ci_high']:+.4f}] -> **{verdict(cmp_both_vs_ga)}**.

## Result 2 - how much of last season's gap persists

Regression of next season's goals conceded per match (team-clustered 95% intervals):

- goals conceded alone: coefficient {only_ga['coef']:.2f} [{only_ga['ci_low']:.2f}, {only_ga['ci_high']:.2f}]
- xG conceded alone: coefficient {only_xg['coef']:.2f} [{only_xg['ci_low']:.2f}, {only_xg['ci_high']:.2f}]
- both together: goals {both_ga['coef']:.2f} [{both_ga['ci_low']:.2f}, {both_ga['ci_high']:.2f}],
  xG {both_xg['coef']:.2f} [{both_xg['ci_low']:.2f}, {both_xg['ci_high']:.2f}]

Reparametrised, the `goals` coefficient in the joint model is the share of last season's
*gap between goals conceded and xG conceded* that carries into the next season: here
{both_ga['coef']:.0%}, with a 95% interval of [{both_ga['ci_low']:.0%}, {both_ga['ci_high']:.0%}].
The point estimate says part of the gap persists and part reverts, but the interval is wide
and its lower end is close to zero, so the data are also compatible with a small persistent
component. Possible explanations, not tested here: goalkeeper quality and defensive
structure, which pre-shot xG does not see.

## Worked example - the biggest year-over-year deteriorations

Exact decomposition of the change in goals conceded per match into shot **volume**, shot
**quality** (xG per shot) and **conversion** (goals vs xG: goalkeeper, finishing, luck, own
goals). `z` compares the conversion change with a rough Poisson standard error. The last
column is the same team's goals conceded per match in the following season (n/a if
that season is not in the study).

| Team and seasons | Goals conceded per match | Volume | Quality | Conversion | One season later |
|---|---|---|---|---|---|
{chr(10).join(mdrow(r) for _, r in jumps.iterrows())}

## Limitations

- {len(pairs)} pairs is a small sample; intervals are wide and several differences are not
  significant. Promoted and relegated teams are not in the pairs by construction.
- 2024/25 has 374 of 380 matches in the dump (12 teams have 37 matches); rates are per match.
- xG is Understat's model, built before the shot. It does not see goalkeeper positioning or
  shot placement, so the conversion term mixes skill and luck.
- The decomposition is descriptive; it does not establish causes.
"""
    (ROOT / "reports/persistence_study.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
