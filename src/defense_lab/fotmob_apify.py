"""Adapter: FotMob match records exported from the Apify actor ``abotapi/fotmob-scraper``.

Input: the JSON dataset exported from Apify (a list of ``type == "match"`` records, run with
``includeEvents`` on so that every record carries a ``shotmap``). Output: the canonical
shots / matches tables of :mod:`defense_lab.schema`.

Only values verified on real records are mapped. Anything else raises, so that an unseen
category is a visible error rather than silently wrong data. In particular, own goals are
NOT handled yet: no real example has been inspected, so their team semantics are unknown.

Do not mix this source with the Understat dump in one analysis: the two use different xG
models. Compare seasons only within the same source.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from .schema import MATCH_COLUMNS, SHOT_COLUMNS, validate_matches, validate_shots

PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0   # FotMob coordinates, attacking towards x = 105
EVENT_MAP = {"Goal": "goal", "Miss": "missed", "Post": "post"}   # AttemptSaved is split by `isBlocked`
SITUATION_MAP = {
    "RegularPlay": "open_play",
    "FastBreak": "open_play",       # a sub-type of open play: the distinction is dropped
    "FromCorner": "corner",
    "SetPiece": "set_piece",
    "ThrowInSetPiece": "set_piece",   # counted as set play in FotMob xG split (verified)
    "FreeKick": "direct_free_kick",
    "Penalty": "penalty",
}
SHOT_TYPE_MAP = {"RightFoot": "right_foot", "LeftFoot": "left_foot", "Header": "head"}


def read_records(*paths: str | Path) -> list[dict]:
    """Read one or more Apify JSON exports into a single list of records."""
    records: list[dict] = []
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        records.extend(data if isinstance(data, list) else [data])
    return records


def season_start_year(ts: pd.Timestamp) -> int:
    """Seasons run July-June: a match in March 2027 belongs to season 2026."""
    return ts.year if ts.month >= 7 else ts.year - 1


def _strict(mapping: dict[str, str], value: str, what: str) -> str:
    if value not in mapping:
        raise ValueError(f"unknown {what} value from FotMob: {value!r} (not yet verified)")
    return mapping[value]


def _outcome(shot: dict) -> str:
    if shot["isOwnGoal"]:
        raise NotImplementedError(
            "own goal found in a shotmap: its team semantics have not been verified yet"
        )
    if shot["eventType"] == "AttemptSaved":
        return "blocked" if shot["isBlocked"] else "saved"
    return _strict(EVENT_MAP, shot["eventType"], "eventType")


def _usable(records: list[dict]) -> list[dict]:
    """Keep finished, non-cancelled matches that carry a shotmap; one record per match."""
    by_id: dict[int, dict] = {}
    for rec in records:
        if rec.get("type") != "match":
            continue
        by_id[int(rec["matchId"])] = rec          # a re-scraped match replaces the older one
    kept, no_shotmap = [], []
    for mid, rec in by_id.items():
        if not rec.get("finished") or rec.get("cancelled"):
            continue
        if not rec.get("shotmap"):
            no_shotmap.append(mid)
            continue
        kept.append(rec)
    if no_shotmap:
        warnings.warn(
            f"{len(no_shotmap)} finished match(es) without shotmap were excluded: {no_shotmap}",
            stacklevel=3,
        )
    return kept


def to_canonical(records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert Apify FotMob match records to the canonical (shots, matches) tables."""
    rows, match_rows = [], []
    for rec in _usable(records):
        mid = int(rec["matchId"])
        date = pd.to_datetime(rec["matchTimeUtc"]).tz_convert(None)
        home, away = rec["homeTeam"], rec["awayTeam"]
        names = {int(home["id"]): (home["name"], away["name"], True),
                 int(away["id"]): (away["name"], home["name"], False)}
        season = season_start_year(date)
        match_rows.append({
            "match_id": mid, "season": season, "date": date,
            "home_team": home["name"], "away_team": away["name"],
            "home_goals": int(rec["homeScore"]), "away_goals": int(rec["awayScore"]),
        })
        for s in rec["shotmap"]:
            if int(s["teamId"]) not in names:
                raise ValueError(f"match {mid}: shot by unknown team id {s['teamId']}")
            team, opponent, is_home = names[int(s["teamId"])]
            rows.append({
                "match_id": mid, "shot_id": int(s["id"]), "season": season, "date": date,
                "minute": int(s["min"]), "team": team, "opponent": opponent,
                "is_home": is_home, "player": s["playerName"],
                "x": s["x"] / PITCH_LENGTH, "y": s["y"] / PITCH_WIDTH,
                "xg": float(s["expectedGoals"]), "xgot": float(s["expectedGoalsOnTarget"]),
                "outcome": _outcome(s),
                "situation": _strict(SITUATION_MAP, s["situation"], "situation"),
                "shot_type": _strict(SHOT_TYPE_MAP, s["shotType"], "shotType"),
                "source": "fotmob_apify",
            })
    shots = pd.DataFrame(rows, columns=SHOT_COLUMNS)
    matches = pd.DataFrame(match_rows, columns=MATCH_COLUMNS)
    validate_shots(shots)
    validate_matches(matches)
    return shots.reset_index(drop=True), matches.reset_index(drop=True)


def _stat(rec: dict, key: str) -> tuple[float, float] | None:
    for row in rec.get("teamStats", []):
        if row.get("key") == key and row.get("home") is not None:
            return float(row["home"]), float(row["away"])
    return None


def check_against_team_stats(records: list[dict], shots: pd.DataFrame,
                             xg_tol: float = 0.05) -> pd.DataFrame:
    """Compare shot-level totals with the match's own team statistics, match by match.

    Returns one row per match with differences (shots count, xG) and a ``flag`` column that
    is True when the shot count differs or an xG difference exceeds ``xg_tol``.
    """
    out = []
    for rec in _usable(records):
        mid = int(rec["matchId"])
        s = shots[shots["match_id"] == mid]
        n_home, n_away = int(s["is_home"].sum()), int((~s["is_home"]).sum())
        xg_home, xg_away = s[s["is_home"]]["xg"].sum(), s[~s["is_home"]]["xg"].sum()
        off_shots, off_xg = _stat(rec, "total_shots"), _stat(rec, "expected_goals")
        row = {"match_id": mid, "shots_home_diff": None, "shots_away_diff": None,
               "xg_home_diff": None, "xg_away_diff": None}
        if off_shots:
            row["shots_home_diff"], row["shots_away_diff"] = n_home - off_shots[0], n_away - off_shots[1]
        if off_xg:
            row["xg_home_diff"], row["xg_away_diff"] = xg_home - off_xg[0], xg_away - off_xg[1]
        out.append(row)
    df = pd.DataFrame(out)
    shot_bad = df[["shots_home_diff", "shots_away_diff"]].fillna(0).abs().sum(axis=1) > 0
    xg_bad = df[["xg_home_diff", "xg_away_diff"]].fillna(0).abs().max(axis=1) > xg_tol
    df["flag"] = shot_bad | xg_bad
    return df
