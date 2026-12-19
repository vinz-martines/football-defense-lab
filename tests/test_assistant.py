"""Tests for the assistant: tools, the loop, the Ollama parsing and the scoring harness.

No language model is needed: a scripted client stands in for it. The table is SYNTHETIC.
"""

import io
import json
import urllib.error

import numpy as np
import pandas as pd
import pytest

from defense_lab.assistant import ollama_client, tools
from defense_lab.assistant.agent import run_agent
from defense_lab.assistant.evaluation import build_cases, evaluate, summary

TEAMS = ["Inter", "Napoli", "AC Milan", "Torino", "Lazio", "Roma", "Genoa", "Parma"]


def make_table(seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, 0.25, len(TEAMS))
    rows = []
    for season in range(2018, 2025):
        for i, team in enumerate(TEAMS):
            shots = 11.0 + rng.normal(0, 1.0)
            per_shot = (1.2 + skill[i] + rng.normal(0, 0.08)) / shots
            xga_pm = shots * per_shot
            ga_pm = max(xga_pm + rng.normal(0, 0.2), 0.3)
            rows.append({"season": season, "team": team, "matches": 38,
                         "goals_against": round(ga_pm * 38), "goals_for": 50,
                         "shots_against": shots * 38, "xga": xga_pm * 38,
                         "penalties_against": 3, "xga_np": xga_pm * 38 - 2,
                         "ga_pm": round(ga_pm * 38) / 38, "xga_pm": xga_pm, "sa_pm": shots,
                         "xg_per_shot_against": per_shot})
    # a partial season must never be offered
    rows.append({**rows[0], "season": 2025, "matches": 3})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return make_table()


# ---- tools -------------------------------------------------------------------------------

def test_parse_season_accepts_common_forms():
    assert tools.parse_season("2023/24") == 2023
    assert tools.parse_season("2023-24") == 2023
    assert tools.parse_season(2023) == 2023
    assert tools.parse_season("2023/25") is None
    assert tools.parse_season("last year") is None


def test_resolve_team_alias_substring_and_ambiguity(table):
    assert tools.resolve_team(table, "milan") == "AC Milan"
    assert tools.resolve_team(table, " INTER ") == "Inter"
    assert tools.resolve_team(table, "internazionale") == "Inter"
    assert tools.resolve_team(table, "a") is None      # ambiguous
    assert tools.resolve_team(table, "Barcelona") is None


def test_team_season_matches_the_table(table):
    r = tools.team_season(table, "milan", "2022/23")
    row = table[(table["team"] == "AC Milan") & (table["season"] == 2022)].iloc[0]
    assert r["team"] == "AC Milan" and r["season"] == "2022/23"
    assert r["goals_conceded_per_match"] == pytest.approx(row["ga_pm"], abs=0.005)


def test_errors_are_readable_and_never_raise(table):
    assert "valid_teams" in tools.team_season(table, "Barcelona", "2023/24")
    partial = tools.team_season(table, "Inter", "2025/26")
    assert "valid_seasons" in partial and "2025/26" not in partial["valid_seasons"]
    assert "consecutive" in tools.explain_change(table, "Inter", "2020/21", "2022/23")["error"]
    assert "Unknown tool" in tools.dispatch(table, "nope", {})["error"]
    assert "Bad arguments" in tools.dispatch(table, "team_season", {"club": "x"})["error"]
    assert "error" in tools.largest_changes(table, "sideways")


def test_explain_change_carries_the_noise_check(table):
    r = tools.explain_change(table, "Inter", "2022/23", "2023/24")
    product = r["factor_shot_volume"] * r["factor_shot_quality"] * r["factor_conversion"]
    ratio = r["goals_conceded_per_match_to"] / r["goals_conceded_per_match_from"]
    assert product == pytest.approx(ratio, rel=0.03)
    assert isinstance(r["z_conversion"], float) and any("Noise check" in s for s in r["explanation"])


def test_forecast_has_no_actual_for_the_last_season(table):
    last = tools.forecast(table, "Inter", "2024/25")
    assert last["actual_available"] is False and last["actual_goals_conceded_per_match"] is None
    assert last["rough_range"][0] < last["expected_goals_conceded_per_match"] < last["rough_range"][1]
    past = tools.forecast(table, "Inter", "2022/23")
    assert past["actual_available"] is True and "not a prediction" in past["caveat"]


def test_largest_changes_are_sorted_and_capped(table):
    worse = tools.largest_changes(table, "worse", 3)["changes"]
    better = tools.largest_changes(table, "better", 50)["changes"]
    assert len(worse) == 3 and len(better) == 10
    assert worse[0]["pct_change"] >= worse[-1]["pct_change"]
    assert better[0]["pct_change"] <= better[-1]["pct_change"]


# ---- the loop ------------------------------------------------------------------------------

class Scripted:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools_):
        self.seen.append(len(messages))
        return self.replies.pop(0)


def call(name, **args):
    return {"name": name, "arguments": args}


def test_loop_runs_tool_then_answers(table):
    client = Scripted([{"content": "", "tool_calls": [call("team_season", team="Inter",
                                                           season="2023/24")]},
                       {"content": "Done.", "tool_calls": []}])
    res = run_agent("q", client, table)
    assert res.answer == "Done." and res.stopped == "answered"
    assert [c["name"] for c in res.trace] == ["team_season"]
    assert res.trace[0]["result"]["team"] == "Inter"
    assert client.seen == [2, 4]        # system+user, then + assistant call + tool result


def test_loop_survives_bad_calls_and_string_arguments(table):
    client = Scripted([
        {"content": "", "tool_calls": [{"name": "nope", "arguments": {}},
                                       {"name": "team_season",
                                        "arguments": json.dumps({"team": "Inter",
                                                                 "season": "2023/24"})}]},
        {"content": "ok", "tool_calls": []}])
    res = run_agent("q", client, table)
    assert "error" in res.trace[0]["result"] and res.trace[1]["result"]["team"] == "Inter"


def test_loop_stops_after_max_steps(table):
    forever = [{"content": "", "tool_calls": [call("list_teams")]}] * 10
    res = run_agent("q", Scripted(forever), table, max_steps=3)
    assert res.stopped == "max_steps" and len(res.trace) == 3


# ---- Ollama --------------------------------------------------------------------------------

def test_parse_reply_reads_tool_calls_and_plain_text():
    data = {"message": {"content": "", "tool_calls": [
        {"function": {"name": "forecast", "arguments": {"team": "Inter", "season": "2024/25"}}}]}}
    assert ollama_client.parse_reply(data)["tool_calls"] == [
        {"name": "forecast", "arguments": {"team": "Inter", "season": "2024/25"}}]
    assert ollama_client.parse_reply({"message": {"content": "hi"}}) == {
        "content": "hi", "tool_calls": []}


def test_client_posts_the_request_and_explains_a_connection_error(monkeypatch):
    sent = {}

    def fake_urlopen(req, timeout):
        sent["url"], sent["body"] = req.full_url, json.loads(req.data)
        return io.BytesIO(json.dumps({"message": {"content": "hi"}}).encode())

    monkeypatch.setattr(ollama_client.urllib.request, "urlopen", fake_urlopen)
    reply = ollama_client.OllamaClient("m", "http://h:1/").chat([{"role": "user", "content": "x"}],
                                                                tools.TOOL_SPECS)
    assert reply["content"] == "hi" and sent["url"] == "http://h:1/api/chat"
    assert sent["body"]["options"]["temperature"] == 0 and sent["body"]["stream"] is False

    def refuse(req, timeout):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(ollama_client.urllib.request, "urlopen", refuse)
    with pytest.raises(RuntimeError, match="ollama pull m"):
        ollama_client.OllamaClient("m", "http://h:1").chat([], [])


# ---- the scoring harness -------------------------------------------------------------------

class Oracle:
    """Makes exactly the expected calls, then gives the case's reference answer."""

    def __init__(self, cases):
        self.by_question = {c.question: c for c in cases}

    def chat(self, messages, tools_):
        case = self.by_question[messages[1]["content"]]
        done = sum(m["role"] == "tool" for m in messages)
        if done < len(case.calls):
            name, args = case.calls[done]
            return {"content": "", "tool_calls": [{"name": name, "arguments": args}]}
        return {"content": case.reference, "tool_calls": []}


def test_the_oracle_passes_every_case(table):
    cases = build_cases(table)
    assert len(cases) == 12
    s = summary(evaluate(Oracle(cases), table, cases))
    assert s == {"n": 12, "tool_ok": 12, "answer_ok": 12, "both": 12}


def test_wrong_answers_and_missing_tools_are_caught(table):
    cases = build_cases(table)

    class WrongNumbers(Oracle):
        def chat(self, messages, tools_):
            r = super().chat(messages, tools_)
            return r if r["tool_calls"] else {"content": "It was 9.99.", "tool_calls": []}

    wrong = summary(evaluate(WrongNumbers(cases), table, cases))
    assert wrong["tool_ok"] == 12 and wrong["answer_ok"] < 6

    class Lazy:
        def chat(self, messages, tools_):
            return {"content": "I think about 1.0.", "tool_calls": []}

    lazy = summary(evaluate(Lazy(), table, cases))
    assert lazy["tool_ok"] <= 4 and lazy["both"] <= 2
