"""Shared SYNTHETIC fixtures shaped like the Understat dump. Not real match data."""

import pandas as pd
import pytest


def raw_row(**kw):
    base = {
        "league": "Serie_A", "id": 1.0, "minute": 10.0, "result": "SavedShot", "X": 0.9,
        "Y": 0.5, "xG": 0.10, "player": "P", "h_a": "h", "player_id": 1.0,
        "situation": "OpenPlay", "season": 2014.0, "shotType": "RightFoot", "match_id": 1.0,
        "home_team": "Alpha", "away_team": "Beta", "home_goals": 0.0, "away_goals": 1.0,
        "date": "2014-09-01 18:00:00", "player_assisted": None, "lastAction": "Pass",
        "home_away": None,
    }
    base.update(kw)
    return base


@pytest.fixture
def raw_dump() -> pd.DataFrame:
    """Match 1: Alpha 0-1 Beta, the goal is an own goal by an Alpha player (side 'h').
    Match 2 (2022 style, side stored in `home_away`): Beta 2-0 Alpha, a penalty goal and a goal.
    Team name alias 'Parma Calcio 1913' appears in match 3.
    """
    rows = [
        raw_row(id=1, result="OwnGoal", xG=0.0, h_a="h"),
        raw_row(id=2, result="MissedShots", xG=0.05, h_a="a", away_team="Beta"),
        raw_row(id=3, result="BlockedShot", xG=0.08, h_a="h"),
        raw_row(id=10, match_id=2, season=2022, home_team="Beta", away_team="Alpha",
                home_goals=2, away_goals=0, result="Goal", xG=0.76, situation="Penalty",
                h_a=None, home_away="h", date="2022-09-01 18:00:00"),
        raw_row(id=11, match_id=2, season=2022, home_team="Beta", away_team="Alpha",
                home_goals=2, away_goals=0, result="Goal", xG=0.30, h_a=None, home_away="h",
                date="2022-09-01 18:00:00"),
        raw_row(id=12, match_id=2, season=2022, home_team="Beta", away_team="Alpha",
                home_goals=2, away_goals=0, result="SavedShot", xG=0.20, h_a=None,
                home_away="a", date="2022-09-01 18:00:00"),
        raw_row(id=20, match_id=3, season=2022, home_team="Parma Calcio 1913",
                away_team="Alpha", home_goals=0, away_goals=0, result="MissedShots", xG=0.02,
                h_a=None, home_away="h", date="2022-09-08 18:00:00"),
    ]
    return pd.DataFrame(rows)
