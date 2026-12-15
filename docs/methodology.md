# Methodology

What the numbers in this repository mean, how they are computed, and where they stop being
reliable. Figures quoted here come from `reports/persistence_study.md`, which is regenerated
by `scripts/run_persistence_study.py`.

## 1. Data

- **Shots**: Understat shot-level data for Serie A, 2014/15 - 2024/25, read from the
  `worldfootballR` data dump (110,026 shots, 4,204 matches). Each shot has a position, minute,
  situation, outcome and a pre-shot expected-goals value (xG).
- **Canonical schema** (`schema.py`): every source is converted to the same shots and matches
  tables, and all analysis reads only those. Unknown categories raise an error instead of being
  silently mapped.
- **Checks**: goals reconstructed from shots (own goals included) match the official score in
  all 4,204 matches.
- **Coverage**: 2024/25 has 374 of 380 matches. 2025/26 has only 30 matches in the dump, so it
  is not used. Rates are per match.
- **Sources are never mixed.** Understat and FotMob use different xG models. A second adapter
  (`fotmob_apify.py`) is tested on three real matches but is not used in any result here.

## 2. Definitions

For one team in one season, per match:

- *Shots conceded* (S): shots taken by opponents, own goals excluded.
- *xG conceded* (xGA): sum of the xG of those shots.
- *Goals conceded* (GA): from the official score, own goals included.

## 3. The decomposition

An exact identity, not a model:

    GA = S x (xGA / S) x (GA / xGA)
       = volume x quality x conversion

- **volume**: how many shots the team concedes;
- **quality**: how good those shots are (xG per shot);
- **conversion**: goals conceded per unit of xG conceded. It collects everything the xG model
  does not see: goalkeeper, finishing, luck, own goals and flaws in the xG model itself.

Between two seasons the log change of GA is the sum of the three log changes, so the three
factors multiply to the total change. The comparison is always **a team against its own
previous season**.

**Noise check (z).** `z = Δlog(conversion) / sqrt(1/GA_from + 1/GA_to)`. The denominator is a
rough Poisson standard error of a ratio of two goal counts. |z| below 2 is the size of change
chance alone produces in a typical season. It is an approximation: it ignores uncertainty in
the xG values and assumes goals are Poisson.

**Ranking.** The app compares the total change with every other consecutive-season change of
a team in the data (170 cases).

## 4. Persistence study

Question: does last season's xG conceded predict next season's goals conceded better than last
season's goals conceded do?

- 170 team pairs of consecutive seasons (10 transitions); team-seasons with fewer than 30
  matches are excluded. Promoted and relegated teams drop out by construction.
- All variables are measured relative to the league average of their own season.
- Evaluation is leave-one-season-out: the model never sees the season it predicts.
- Uncertainty: team-clustered bootstrap (5,000 resamples, seed 7) and team-clustered OLS.

| model | RMSE (goals per match) | vs league average |
|---|---:|---:|
| league average (no team effect) | 0.328 | - |
| goals conceded | 0.245 | -25.3% |
| xG conceded | 0.236 | -27.9% |
| goals + xG conceded | 0.234 | -28.6% |
| shot volume + shot quality | 0.236 | -27.9% |

- xG predicts slightly better than goals, but the gap is **not distinguishable from noise**
  (mean squared-error difference +0.0041, 95% interval [-0.0049, +0.0137]).
- About 78% of the gap between a team's xG conceded and the league average carries into the
  next season (coefficient 0.78, 95% interval [0.62, 0.94]); the rest reverts.
- In the joint model, the part of last season's *goals-minus-xG gap* that persists is 28%, with
  an interval of [3%, 54%]. The estimate is imprecise; the data are compatible with a small
  persistent component (for example goalkeeper quality). This was not tested.

## 5. The forecast in the app

Expected goals conceded next season = league average of the current season + intercept +
slope x (team xG conceded - league average xG conceded), with the slope and intercept fitted
on all pairs **except** the transition being forecast.

- It assumes the league average stays where it is.
- The range is +/- 1.96 residual standard deviations (about +/- 0.47 goals per match). It is
  approximate (normal, constant variance) and wide on purpose.
- For past seasons the actual value is shown next to the forecast: an honest backtest.
- It is a tendency, not a prediction of a result. It does not know about transfers, coaches,
  injuries or schedule.

## 6. Limitations

- 170 pairs is a small sample; intervals are wide and most differences are not significant.
- xG is pre-shot: it does not see goalkeeper position or shot placement.
- The decomposition describes what changed; it does not establish why.
- The dump stops in September 2025, so recent seasons are not covered.
- Results hold for Serie A in this period and one provider's xG model.

## 7. What event data cannot show, and what I would add

Event data records what happens at the ball. A defence is also judged by what happens away
from it. With tracking data I would look first at: defensive line height and compactness at the
moment of each shot, pressure on the shooter and on the passer before it, and goalkeeper
position. These would split the *conversion* term, which here is a single unexplained number,
into parts that can be reasoned about. I have not done this: there is no tracking data in this
repository.
