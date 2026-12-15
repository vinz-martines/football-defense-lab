"""Tests for the persistence fit and the next-season forecast."""

import math

import numpy as np
import pandas as pd
import pytest

from defense_lab.forecast import fit_persistence, forecast_next


def test_fit_recovers_an_exact_line():
    x = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
    pairs = pd.DataFrame({"xga_pm": x, "ga_next": 0.01 + 0.8 * x})
    fit = fit_persistence(pairs)
    assert fit["slope"] == pytest.approx(0.8) and fit["intercept"] == pytest.approx(0.01)
    assert fit["resid_sd"] == pytest.approx(0.0, abs=1e-9)


def make_table(n_seasons=5, n_teams=8, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, 0.25, n_teams)
    rows = []
    for season in range(2018, 2018 + n_seasons):
        for i in range(n_teams):
            xga = 1.2 + skill[i] + rng.normal(0, 0.05)
            ga = xga + rng.normal(0, 0.15)
            rows.append({"season": season, "team": f"T{i}", "matches": 38, "ga_pm": ga,
                         "xga_pm": xga, "sa_pm": 11.0, "xg_per_shot_against": xga / 11.0})
    return pd.DataFrame(rows)


def test_forecast_shrinks_towards_league_and_hides_the_future():
    t = make_table()
    f = forecast_next(t, "T0", 2019)
    assert not math.isnan(f["actual"])                    # 2020 exists: a backtest
    assert f["low"] < f["pred"] < f["high"]
    assert 0 < f["slope"] < 1.5
    last = forecast_next(t, "T0", 2022)
    assert math.isnan(last["actual"])                     # 2023 is not in the data
    gap = abs(last["pred"] - last["league_ga"])
    assert gap <= abs(last["xga_pm"] - last["league_xga"]) * 1.5 + 0.3


def test_held_out_transition_is_excluded_from_the_fit():
    t = make_table()
    f_all = forecast_next(t, "T0", 2019)
    assert f_all["n_pairs"] == 8 * 3                      # 4 transitions minus the held-out one
