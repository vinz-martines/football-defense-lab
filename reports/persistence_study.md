# Does shot quality predict next season's defence?

Data: Understat shot-level xG for Serie A, 2014/15 - 2024/25 (via the `worldfootballR` data
dump; see README for coverage and provenance). 170 team pairs of consecutive
seasons, 10 season transitions. Team-seasons with fewer than 30
matches are excluded. All variables are measured relative to the league average of their
own season. Evaluation is leave-one-season-out.

![cv](figures/persistence_cv.png)

## Result 1 - xG conceded vs goals conceded as predictors

| model                           |   rmse |   vs baseline (%) |
|:--------------------------------|-------:|------------------:|
| league average (no team effect) |  0.328 |               0   |
| goals conceded                  |  0.245 |             -25.3 |
| xG conceded                     |  0.236 |             -27.9 |
| goals + xG conceded             |  0.234 |             -28.6 |
| shot volume + shot quality      |  0.236 |             -27.9 |

- xG conceded predicts next season's goals conceded slightly better than goals conceded
  (RMSE 0.236 vs
  0.245).
- Is that gap real? Mean squared-error difference (goals minus xG model):
  +0.0041, 95% team-clustered bootstrap interval
  [-0.0049, +0.0137] -> **NOT distinguishable from noise**
  at this sample size.
- Adding xG to goals vs goals alone: -0.0052
  [-0.0121, +0.0009] -> **NOT distinguishable from noise**.

## Result 2 - how much of last season's gap persists

Regression of next season's goals conceded per match (team-clustered 95% intervals):

- goals conceded alone: coefficient 0.72 [0.58, 0.86]
- xG conceded alone: coefficient 0.78 [0.62, 0.94]
- both together: goals 0.28 [0.03, 0.54],
  xG 0.53 [0.25, 0.81]

Reparametrised, the `goals` coefficient in the joint model is the share of last season's
*gap between goals conceded and xG conceded* that carries into the next season: here
28%, with a 95% interval of [3%, 54%].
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
| Torino 2018/19 -> 2019/20 | 0.97 -> 1.79 | x1.30 | x0.98 | x1.45 (z=+1.8) | 1.82 |
| Napoli 2022/23 -> 2023/24 | 0.74 -> 1.26 | x1.08 | x1.23 | x1.29 (z=+1.1) | 0.71 |
| Roma 2017/18 -> 2018/19 | 0.74 -> 1.26 | x1.29 | x1.04 | x1.28 (z=+1.0) | 1.34 |
| Inter 2023/24 -> 2024/25 | 0.58 -> 0.92 | x1.01 | x1.26 | x1.26 (z=+0.8) | n/a |
| Sassuolo 2015/16 -> 2016/17 | 1.05 -> 1.61 | x1.25 | x1.18 | x1.03 (z=+0.2) | 1.55 |
| Bologna 2023/24 -> 2024/25 | 0.84 -> 1.24 | x0.78 | x1.33 | x1.41 (z=+1.5) | n/a |
| Parma 2019/20 -> 2020/21 | 1.50 -> 2.18 | x0.78 | x1.33 | x1.41 (z=+2.0) | n/a |
| Sampdoria 2014/15 -> 2015/16 | 1.11 -> 1.61 | x1.15 | x1.18 | x1.06 (z=+0.3) | 1.45 |

## Limitations

- 170 pairs is a small sample; intervals are wide and several differences are not
  significant. Promoted and relegated teams are not in the pairs by construction.
- 2024/25 has 374 of 380 matches in the dump (12 teams have 37 matches); rates are per match.
- xG is Understat's model, built before the shot. It does not see goalkeeper positioning or
  shot placement, so the conversion term mixes skill and luck.
- The decomposition is descriptive; it does not establish causes.
