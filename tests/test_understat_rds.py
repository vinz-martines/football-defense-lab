import pytest

from defense_lab.schema import check_goal_reconciliation
from defense_lab.understat_rds import to_canonical
from tests.conftest import raw_row  # noqa: F401  (synthetic fixture helper)


def test_side_is_merged_from_both_columns(raw_dump):
    shots, _ = to_canonical(raw_dump)
    m2 = shots[shots["match_id"] == 2]
    assert set(m2["team"]) == {"Beta", "Alpha"}
    assert m2[m2["outcome"] == "goal"]["team"].eq("Beta").all()


def test_own_goal_belongs_to_team_that_conceded(raw_dump):
    shots, matches = to_canonical(raw_dump)
    og = shots[shots["outcome"] == "own_goal"].iloc[0]
    assert og["team"] == "Alpha" and og["opponent"] == "Beta"
    assert check_goal_reconciliation(shots, matches).empty


def test_team_aliases_are_normalised(raw_dump):
    _, matches = to_canonical(raw_dump)
    assert "Parma Calcio 1913" not in set(matches["home_team"])
    assert "Parma" in set(matches["home_team"])


def test_unknown_outcome_fails_loudly(raw_dump):
    raw_dump.loc[0, "result"] = "SomethingNew"
    with pytest.raises(ValueError, match="unknown result"):
        to_canonical(raw_dump)


def test_missing_side_fails_loudly(raw_dump):
    raw_dump.loc[0, "h_a"] = None
    with pytest.raises(ValueError, match="shooter's side"):
        to_canonical(raw_dump)


def test_reconciliation_detects_a_wrong_score(raw_dump):
    shots, matches = to_canonical(raw_dump)
    matches.loc[matches["match_id"] == 2, "home_goals"] = 5
    assert list(check_goal_reconciliation(shots, matches)["match_id"]) == [2]
