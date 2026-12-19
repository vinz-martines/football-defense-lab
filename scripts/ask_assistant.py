"""Ask one question. Needs Ollama running locally and the table in app/data.

    python scripts/ask_assistant.py "Why did Inter concede fewer goals in 2023/24?"
    python scripts/ask_assistant.py --model llama3.1:8b "..."
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from defense_lab.assistant.agent import run_agent
from defense_lab.assistant.ollama_client import DEFAULT_MODEL, OllamaClient

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--model", default=DEFAULT_MODEL)
    args = p.parse_args()
    table = pd.read_csv(ROOT / "app" / "data" / "team_season_defense.csv")
    res = run_agent(args.question, OllamaClient(args.model), table)
    for c in res.trace:
        print(f"[tool] {c['name']}({c['arguments']})")
    print(res.answer)


if __name__ == "__main__":
    main()
