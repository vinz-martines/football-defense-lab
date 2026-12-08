import pytest

from defense_lab.fotmob import FotMobError, extract_shots

# SYNTHETIC payload, shaped like FotMob's shotmap. Not real match data.
FAKE = {
    "props": {"pageProps": {"content": {"shotmap": {"shots": [
        {"id": 1, "min": 12, "playerName": "A", "teamId": 10, "eventType": "Goal",
         "situation": "RegularPlay", "shotType": "RightFoot", "isOwnGoal": False,
         "expectedGoals": 0.31, "expectedGoalsOnTarget": 0.8, "x": 94.0, "y": 32.0},
        {"id": 2, "min": 55, "playerName": "B", "teamId": 20, "eventType": "Miss",
         "situation": "FromCorner", "shotType": "Header", "isOwnGoal": False,
         "expectedGoals": 0.05, "expectedGoalsOnTarget": None, "x": 88.0, "y": 20.0},
    ]}}}}
}


def test_extract_shots_shape_and_values():
    df = extract_shots(FAKE)
    assert len(df) == 2
    assert df["expectedGoals"].sum() == pytest.approx(0.36)


def test_extract_shots_missing_columns_are_filled():
    df = extract_shots({"shotmap": [{"id": 1, "expectedGoals": 0.1}]})
    assert "situation" in df.columns


def test_extract_shots_raises_without_shotmap():
    with pytest.raises(FotMobError):
        extract_shots({"props": {}})
