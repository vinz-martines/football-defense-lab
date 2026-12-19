"""The tool-calling loop. The model backend is any object with a ``chat`` method."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd

from .tools import TOOL_SPECS, dispatch

SYSTEM_PROMPT = (
    "You answer questions about goals conceded by Serie A teams, 2014/15 to 2024/25 "
    "(Understat expected goals). Use ONLY the results of the tools: never invent or recall "
    "numbers. If a tool returns an error, or the data do not cover the question (for example "
    "a season after 2024/25), say so plainly and stop. If the question is not about this data "
    "(predicting titles, transfers, betting), say what you can answer instead and do not call "
    "tools. Seasons are labelled like '2023/24'. When you report a z value, say that below 2 in "
    "absolute value is within ordinary noise. Reply in the language of the question, in at most "
    "six short sentences."
)


class ChatClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        """Return {"content": str, "tool_calls": [{"name": str, "arguments": dict}, ...]}."""


@dataclass
class AgentResult:
    answer: str
    trace: list[dict] = field(default_factory=list)   # [{"name", "arguments", "result"}]
    stopped: str = "answered"                          # or "max_steps"


def run_agent(question: str, client: ChatClient, table: pd.DataFrame,
              max_steps: int = 5) -> AgentResult:
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    trace: list[dict] = []
    for _ in range(max_steps):
        reply = client.chat(messages, TOOL_SPECS)
        calls = reply.get("tool_calls") or []
        if not calls:
            return AgentResult(reply.get("content", "").strip(), trace)
        messages.append({"role": "assistant", "content": reply.get("content", ""),
                         "tool_calls": [{"function": {"name": c["name"],
                                                      "arguments": c["arguments"]}}
                                        for c in calls]})
        for c in calls:
            args = c["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            result = dispatch(table, c["name"], args)
            trace.append({"name": c["name"], "arguments": args, "result": result})
            messages.append({"role": "tool", "tool_name": c["name"],
                             "content": json.dumps(result)})
    return AgentResult("I could not finish: too many tool calls.", trace, "max_steps")
