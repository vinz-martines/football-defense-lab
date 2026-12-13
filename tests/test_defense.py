import numpy as np
import pandas as pd
import pytest

from defense_lab.defense import decompose_change, team_season_defense
from defense_lab.forecast import build_pairs, cross_validate
from defense_lab.understat_rds import to_canonical


def test_goals_against_use_official_score_and_exclude_own_goals_from_shots(raw_dump):
    shots, matches = to_canonical(raw_dump)
    t = team_season_defense(shots, matches).set_index(["season", "team"])
    alpha = t.loc[(2014, "Alpha")]
    assert alpha["goals_against"] == 1            # the own goal counts as a goal conceded
    assert alpha["shots_against"] == 1            # ...but is not a shot (only Beta's miss)
    assert alpha["xga"] == pytest.approx(0.05)
    beta22 = t.loc[(2022, "Beta")]
    assert beta22["goals_against"] == 0
    assert beta22["penalties_against"] == 0
    alpha22 = t.loc[(2022, "Alpha")]
    assert alpha22["goals_against"] == 2
    assert alpha22["penalties_against"] == 1
    # match 2: non-penalty goal 0.30; match 3: a 0.02 shot by Parma -> 0.32 in total
    assert alpha22["shots_against"] == 3
    assert alpha22["xga_np"] == pytest.approx(0.32)


def _table(rows):
    return pd.DataFrame(rows)


def test_decomposition_terms_sum_to_total_change():
    def row(season, ga, xga, sa, m=38):
        return {"season": season, "team": "X", "matches": m, "goals_against": ga,
                "xga": xga, "shots_against": sa, "ga_pm": ga / m, "xga_pm": xga / m,
                "sa_pm": sa / m, "xg_per_shot_against": xga / sa}

    t = _table([row(2020, 30, 38.0, 380), row(2021, 45, 50.0, 440)])
    d = decompose_change(t, "X", 2020, 2021)
    assert d["volume"] + d["quality"] + d["conversion"] == pytest.approx(d["total_log_change"])
    assert d["pct_change"] == pytest.approx(np.exp(d["total_log_change"]) - 1)


def test_pairs_only_use_consecutive_full_seasons():
    def row(season, team, ga, m=38):
        return {"season": season, "team": team, "matches": m, "ga_pm": ga, "xga_pm": ga,
                "sa_pm": 10.0, "xg_per_shot_against": 0.1}

    rows = [row(2020, "A", 1.0), row(2021, "A", 1.2), row(2023, "A", 1.1),  # gap in 2022
            row(2020, "B", 0.8), row(2021, "B", 0.9, m=20)]                 # partial season
    pairs = build_pairs(_table(rows))
    assert list(zip(pairs["team"], pairs["season_t"])) == [("A", 2020)]


def test_cross_validation_runs_and_baseline_is_first():
    rng = np.random.default_rng(0)
    rows = []
    for season in range(2010, 2016):
        for team in "ABCDEFGH":
            rows.append({"season": season, "team": team, "matches": 38,
                         "ga_pm": 0.0, "xga_pm": 0.0, "sa_pm": 0.0,
                         "xg_per_shot_against": 0.0, "q": rng.normal()})
    t = pd.DataFrame(rows)
    q = t.groupby("team")["q"].transform("first")           # a persistent team quality
    for col in ("ga_pm", "xga_pm"):
        t[col] = q + rng.normal(0, 0.2, len(t))
    t["sa_pm"] = q + rng.normal(0, 0.2, len(t))
    t["xg_per_shot_against"] = q + rng.normal(0, 0.2, len(t))
    pairs = build_pairs(t)
    summary, sq = cross_validate(pairs)
    assert summary["model"].iloc[0].startswith("league average")
    assert summary["rmse"].iloc[1] < summary["rmse"].iloc[0]   # team quality is learnable
    assert len(sq) == len(pairs)
