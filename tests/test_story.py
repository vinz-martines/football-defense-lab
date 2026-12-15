"""Tests for the explanation layer, on a small synthetic team-season table."""

import numpy as np
import pandas as pd
import pytest

from defense_lab.story import all_changes, explain, season_label


def make_table() -> pd.DataFrame:
    rows = []
    for team, base in (("A", 1.0), ("B", 1.2), ("C", 0.8)):
        for i, season in enumerate((2020, 2021, 2022)):
            n, sa = 38, 10.0 + i
            ga = round(base * 38 * (1 + 0.1 * i))
            xga = 40.0 + 2 * i + 5 * (base - 1)
            rows.append({"season": season, "team": team, "matches": n, "goals_against": ga,
                         "goals_for": 40, "shots_against": sa * n, "xga": xga,
                         "penalties_against": 3, "xga_np": xga - 2, "ga_pm": ga / n,
                         "xga_pm": xga / n, "sa_pm": sa, "xg_per_shot_against": xga / (sa * n)})
    return pd.DataFrame(rows)


def test_season_label():
    assert season_label(2023) == "2023/24"
    assert season_label(2099) == "2099/00"


def test_all_changes_counts_consecutive_pairs():
    ch = all_changes(make_table())
    assert len(ch) == 6          # 3 teams x 2 transitions


def test_terms_add_up_and_text_is_consistent():
    t = make_table()
    d = explain(t, "A", 2020, 2021)
    assert d["volume"] + d["quality"] + d["conversion"] == pytest.approx(d["total_log_change"])
    assert d["pct_change"] == pytest.approx(np.expm1(d["total_log_change"]))
    assert any("2020/21" in line for line in d["lines"])
    assert 0 <= d["percentiles"]["total_log_change"] <= 100


def test_noise_wording_follows_z():
    t = make_table()
    d = explain(t, "A", 2020, 2021)
    text = " ".join(d["lines"])
    if abs(d["z_conversion"]) < 2:
        assert "not evidence of a goalkeeper" in text
    else:
        assert "more than chance alone usually produces" in text


def test_lines_show_absolute_values_and_comparator():
    d = explain(make_table(), "A", 2020, 2021)
    text = " ".join(d["lines"])
    assert "previous season" in text and "Shots conceded per match: 10.0 -> 11.0" in text
