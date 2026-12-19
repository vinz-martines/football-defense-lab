"""Score the assistant on the 12-question set and write a markdown report.

    python scripts/eval_assistant.py --model qwen2.5:7b --out docs/assistant_eval.md

Needs Ollama running locally. One run at temperature 0; see the report's caveats.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from defense_lab.assistant.evaluation import evaluate, summary
from defense_lab.assistant.ollama_client import DEFAULT_MODEL, OllamaClient

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    table = pd.read_csv(ROOT / "app" / "data" / "team_season_defense.csv")
    rows = evaluate(OllamaClient(args.model), table)
    s = summary(rows)
    lines = [
        f"# Assistant evaluation: `{args.model}`", "",
        (f"Correct tool use: **{s['tool_ok']}/{s['n']}**. Correct answer: **{s['answer_ok']}/"
         f"{s['n']}**. Both: **{s['both']}/{s['n']}**."), "",
        ("One run, temperature 0, 12 questions written by the author. It shows whether tool "
         "calling works on this data; it is not a benchmark and says nothing about other "
         "questions. Answers are checked for the expected numbers or names, not for wording."),
        "", "| Question | Tools called | Tools ok | Answer ok |", "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['question']} | {', '.join(r['tools']) or '-'} | "
                     f"{'yes' if r['tool_ok'] else 'no'} | {'yes' if r['answer_ok'] else 'no'} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        (ROOT / args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
