"""Tests for the FotMob/Apify adapter. Records are SYNTHETIC, shaped like the real export."""

import copy

import pandas as pd
import pytest

from defense_lab.fotmob_apify import (
    check_against_team_stats,
    season_start_year,
    to_canonical,
)
from defense_lab.schema import check_goal_reconciliation


def shot(sid, team, event="AttemptSaved", blocked=False, xg=0.1, situation="RegularPlay",
         shot_type="RightFoot", own_goal=False, x=90.0, y=34.0, minute=10):
    return {"id": sid, "eventType": event, "teamId": team, "playerId": 1, "playerName": "P",
            "x": x, "y": y, "min": minute, "isBlocked": blocked, "isOwnGoal": own_goal,
            "expectedGoals": xg, "expectedGoalsOnTarget": 0.0, "situation": situation,
            "shotType": shot_type}


def record(match_id=1, when="2026-11-22T19:45:00.000Z", shots=None, finished=True,
           home_score=1, away_score=0):
    shots = shots if shots is not None else [
        shot(1, 10, event="Goal", xg=0.5, situation="Penalty"),     # home goal
        shot(2, 20, blocked=True, xg=0.05),                          # away, blocked
        shot(3, 20, event="Miss", xg=0.07, shot_type="Header"),      # away, missed
    ]
    return {
        "type": "match", "matchId": match_id, "matchTimeUtc": when, "finished": finished,
        "cancelled": False, "homeTeam": {"id": 10, "name": "Home"},
        "awayTeam": {"id": 20, "name": "Away"}, "homeScore": home_score,
        "awayScore": away_score, "shotmap": shots,
        "teamStats": [
            {"key": "total_shots", "home": 1, "away": 2},
            {"key": "expected_goals", "home": "0.50", "away": "0.12"},
        ],
    }


def test_basic_mapping():
    shots, matches = to_canonical([record()])
    assert set(shots["source"]) == {"fotmob_apify"}
    by_id = shots.set_index("shot_id")
    assert by_id.loc[1, ["team", "opponent", "is_home"]].tolist() == ["Home", "Away", True]
    assert by_id.loc[2, "outcome"] == "blocked" and by_id.loc[3, "outcome"] == "missed"
    assert by_id.loc[1, "outcome"] == "goal" and by_id.loc[1, "situation"] == "penalty"
    assert by_id.loc[3, "shot_type"] == "head"
    assert by_id.loc[1, "x"] == pytest.approx(90.0 / 105.0)
    assert matches.iloc[0][["home_team", "away_team", "home_goals", "away_goals"]].tolist() == [
        "Home", "Away", 1, 0]
    assert check_goal_reconciliation(shots, matches).empty


def test_season_runs_july_to_june():
    assert season_start_year(pd.Timestamp("2026-12-13")) == 2026
    assert season_start_year(pd.Timestamp("2027-03-01")) == 2026
    assert season_start_year(pd.Timestamp("2026-07-15")) == 2026
    assert season_start_year(pd.Timestamp("2027-06-30")) == 2026


def test_unknown_categories_fail_loudly():
    with pytest.raises(ValueError, match="eventType"):
        to_canonical([record(shots=[shot(1, 10, event="Unseen")])])
    with pytest.raises(ValueError, match="situation"):
        to_canonical([record(shots=[shot(1, 10, situation="ThrowIn")])])
    with pytest.raises(ValueError, match="shotType"):
        to_canonical([record(shots=[shot(1, 10, shot_type="OtherBodyPart")])])
    with pytest.raises(ValueError, match="unknown team"):
        to_canonical([record(shots=[shot(1, 99)])])


def test_post_is_a_verified_outcome():
    shots, _ = to_canonical([record(shots=[shot(1, 20, event="Post", xg=0.2)],
                                    home_score=0, away_score=0)])
    assert shots.iloc[0]["outcome"] == "post"


def test_throw_in_set_piece_maps_to_set_piece():
    shots, _ = to_canonical([record(shots=[shot(1, 10, situation="ThrowInSetPiece")],
                                    home_score=0, away_score=0)])
    assert shots.iloc[0]["situation"] == "set_piece"


def test_own_goal_is_not_silently_handled():
    rec = record(shots=[shot(1, 10, event="Goal", own_goal=True)])
    with pytest.raises(NotImplementedError, match="own goal"):
        to_canonical([rec])


def test_unfinished_skipped_and_missing_shotmap_warns():
    with pytest.warns(UserWarning, match="without shotmap"):
        shots, matches = to_canonical([
            record(match_id=1),
            record(match_id=2, shots=[]),                 # finished, but no shotmap
            record(match_id=3, finished=False),           # not played yet
        ])
    assert list(matches["match_id"]) == [1]
    assert set(shots["match_id"]) == {1}


def test_rescraped_match_replaces_older_record():
    old, new = record(match_id=1), record(match_id=1)
    new["shotmap"] = new["shotmap"][:2]
    shots, matches = to_canonical([old, new])
    assert len(matches) == 1 and len(shots) == 2


def test_team_stats_check_flags_disagreements():
    rec = record()
    shots, _ = to_canonical([rec])
    assert not check_against_team_stats([rec], shots)["flag"].any()
    bad = copy.deepcopy(rec)
    bad["teamStats"][0]["away"] = 5                       # official says 5 away shots
    assert check_against_team_stats([bad], shots)["flag"].all()
    bad2 = copy.deepcopy(rec)
    bad2["teamStats"][1]["home"] = "0.90"                 # official xG far from the shots'
    assert check_against_team_stats([bad2], shots)["flag"].all()
