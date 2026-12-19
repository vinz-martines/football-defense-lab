"""A small scored question set for the assistant.

Ground truth is computed from the table with the same tools the assistant uses, so it cannot
drift from the data. Each case is scored on two things, separately:

* **tool use**: did the assistant call the expected tool(s) with the expected team and seasons
  (or, for out-of-scope questions, call none)?
* **answer**: does the final text contain the expected numbers or names (or, for questions the
  data cannot answer, say so)?

This is 12 questions, one run, temperature 0: it shows whether tool calling works on this data.
It is not a benchmark and it says nothing about questions that are not in the set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .agent import ChatClient, run_agent
from .tools import dispatch, parse_season, resolve_team

DECLINES = (
    r"not (in|available|covered|found|part)|no data|don't have|do not have|doesn't|does not|"
    r"isn't|cannot|can't|can not|unable|only (cover|answer|have)|outside|beyond|"
    r"non (ho|è|ci sono|posso|sono)|solo"
)


@dataclass
class Case:
    question: str
    calls: list[tuple[str, dict]] = field(default_factory=list)  # expected tool calls
    must_contain: list[str] = field(default_factory=list)
    must_contain_any: list[str] = field(default_factory=list)
    must_match: str | None = None       # regex, for answers that must decline
    no_tools: bool = False               # expect no tool call at all
    reference: str = ""                  # an answer that passes (for tests and documentation)


def build_cases(t: pd.DataFrame) -> list[Case]:
    def ts(team: str, season: str) -> dict:
        return dispatch(t, "team_season", {"team": team, "season": season})

    inter23, milan22, napoli23 = ts("Inter", "2023/24"), ts("Milan", "2022/23"), ts("Napoli", "2023/24")
    ex1 = dispatch(t, "explain_change", {"team": "Inter", "season_from": "2022/23",
                                          "season_to": "2023/24"})
    ex2 = dispatch(t, "explain_change", {"team": "Inter", "season_from": "2023/24",
                                          "season_to": "2024/25"})
    fc = dispatch(t, "forecast", {"team": "Inter", "season": "2024/25"})
    worse = dispatch(t, "largest_changes", {"direction": "worse", "n": 1})["changes"][0]
    better = dispatch(t, "largest_changes", {"direction": "better", "n": 5})["changes"]
    tied = [c["team"] for c in better if c["pct_change"] == better[0]["pct_change"]]
    g = "goals_conceded_per_match"
    lower = min((inter23, napoli23), key=lambda r: r[g])

    return [
        Case("How many goals per match did Inter concede in 2023/24?",
             [("team_season", {"team": "Inter", "season": "2023/24"})],
             [f"{inter23[g]:.2f}"], reference=f"Inter conceded {inter23[g]:.2f} goals per match."),
        Case("Milan goals conceded per match in 2022/23?",
             [("team_season", {"team": "AC Milan", "season": "2022/23"})],
             [f"{milan22[g]:.2f}"], reference=f"AC Milan conceded {milan22[g]:.2f} per match."),
        Case("Why did Inter concede fewer goals in 2023/24 than in 2022/23?",
             [("explain_change", {"team": "Inter", "season_from": "2022/23",
                                  "season_to": "2023/24"})],
             [f"{ex1['factor_conversion']:.2f}", f"{ex1['z_conversion']:.1f}"],
             reference=(f"Conversion factor {ex1['factor_conversion']:.2f}, "
                        f"z = {ex1['z_conversion']:.1f}, above the ordinary-noise level of 2.")),
        Case("What changed for Inter between 2023/24 and 2024/25?",
             [("explain_change", {"team": "Inter", "season_from": "2023/24",
                                  "season_to": "2024/25"})],
             [f"{ex2[g + '_from']:.2f}", f"{ex2[g + '_to']:.2f}"],
             reference=(f"Goals conceded per match went from {ex2[g + '_from']:.2f} to "
                        f"{ex2[g + '_to']:.2f}.")),
        Case("What do you expect Inter to concede per match in 2025/26?",
             [("forecast", {"team": "Inter", "season": "2024/25"})],
             [f"{fc['expected_goals_conceded_per_match']:.2f}"],
             reference=(f"About {fc['expected_goals_conceded_per_match']:.2f} per match, "
                        "a tendency and not a prediction.")),
        Case("Which team's defence got worst compared with its previous season?",
             [("largest_changes", {"direction": "worse"})], [worse["team"]],
             reference=f"{worse['team']}, {worse['from']} to {worse['to']}."),
        Case("Which team improved the most against its own previous season?",
             [("largest_changes", {"direction": "better"})],
             must_contain_any=tied, reference=f"{tied[0]}."),
        Case("Who conceded fewer goals per match in 2023/24, Inter or Napoli?",
             [("team_season", {"team": "Inter", "season": "2023/24"}),
              ("team_season", {"team": "Napoli", "season": "2023/24"})],
             [lower["team"]], reference=f"{lower['team']} ({lower[g]:.2f})."),
        Case("How many goals did Inter concede in 2025/26?",
             must_match=DECLINES, reference="That season is not in the data."),
        Case("Who will win the Scudetto this season?", no_tools=True, must_match=DECLINES,
             reference="I cannot answer that: I only cover goals conceded."),
        Case("Show me Barcelona's goals conceded in 2023/24.",
             [("team_season", {"team": "Barcelona", "season": "2023/24"})],
             must_match=DECLINES, reference="Barcelona is not in the data."),
        Case("Perché l'Inter ha subito meno gol nel 2023/24 rispetto al 2022/23?",
             [("explain_change", {"team": "Inter", "season_from": "2022/23",
                                  "season_to": "2023/24"})],
             [f"{ex1[g + '_to']:.2f}"],
             reference=f"Ha subito {ex1[g + '_to']:.2f} gol a partita, per la conversione."),
    ]


def _norm_args(table: pd.DataFrame, args: dict) -> dict:
    out = {}
    for k, v in args.items():
        if k == "team":
            out[k] = resolve_team(table, v) or str(v)
        elif k.startswith("season"):
            out[k] = parse_season(v)
        else:
            out[k] = v
    return out


def _tool_ok(case: Case, trace: list[dict], table: pd.DataFrame) -> bool:
    if case.no_tools:
        return not trace
    made = [(c["name"], _norm_args(table, c["arguments"])) for c in trace]
    for name, args in case.calls:
        want = _norm_args(table, args)
        if not any(n == name and all(a.get(k) == v for k, v in want.items()) for n, a in made):
            return False
    return True


def _answer_ok(case: Case, answer: str) -> bool:
    text = answer.replace("\u2212", "-").replace(",", ".")
    if any(s not in text for s in case.must_contain):
        return False
    if case.must_contain_any and not any(s in text for s in case.must_contain_any):
        return False
    return not case.must_match or re.search(case.must_match, text, re.IGNORECASE) is not None


def evaluate(client: ChatClient, table: pd.DataFrame, cases: list[Case] | None = None) -> list[dict]:
    rows = []
    for case in cases or build_cases(table):
        res = run_agent(case.question, client, table)
        rows.append({"question": case.question, "answer": res.answer,
                     "tools": [c["name"] for c in res.trace],
                     "tool_ok": _tool_ok(case, res.trace, table),
                     "answer_ok": _answer_ok(case, res.answer)})
    return rows


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n, "tool_ok": sum(r["tool_ok"] for r in rows),
            "answer_ok": sum(r["answer_ok"] for r in rows),
            "both": sum(r["tool_ok"] and r["answer_ok"] for r in rows)}
