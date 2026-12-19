# football-defense-lab

![Streamlit app: Inter 2023/24 to 2024/25, split into shot volume, shot quality and conversion, with a forecast for 2025/26](docs/app-screenshot.png)

Defensive diagnostics for football teams: **when a team starts conceding more, is it a real
problem or noise?** Built around Serie A shot-level xG data.

Motivating question: *why does a team concede many more goals than the season before?*
The toolkit splits the change into shot **volume**, shot **quality** and **conversion**
(goals vs xG), and a ten-season study measures how much of a bad (or good) defensive
season actually carries over to the next one.

## What is in the repository

| Part | What it does |
|---|---|
| `src/defense_lab/schema.py` | Canonical shots / matches tables and validation, including a goal-by-goal reconciliation with the official scores |
| `src/defense_lab/understat_rds.py` | Source adapter for the Understat shot dump (swappable: analysis code only reads the canonical tables) |
| `src/defense_lab/fotmob_apify.py` | Source adapter for FotMob match records exported from an Apify actor (shot-level xG and xGOT); stops loudly on anything not yet verified |
| `src/defense_lab/defense.py` | Team-season defensive table and the exact volume / quality / conversion decomposition |
| `src/defense_lab/forecast.py` | Leave-one-season-out evaluation, team-clustered coefficients, bootstrap comparisons |
| `src/defense_lab/story.py` | Turns a decomposition into plain-language lines, with context against every other team change and a z-score for the conversion term |
| `src/defense_lab/assistant/` | Small assistant: a language model chooses among five tools (team season, explain a change, forecast, largest changes, list teams); every number comes from the tools, not from the model. Backend: a local Ollama server |
| `docs/methodology.md` | Definitions, formulas, study design, how the forecast works and its limits |
| `app/streamlit_app.py` | Streamlit demo: pick a team and a season change, see the volume / quality / conversion split and a next-season tendency |
| `scripts/` | `build_dataset.py` and `build_fotmob_dataset.py` (raw data -> Parquet, with data-quality checks), `run_persistence_study.py` (report + figure), `export_team_table.py` (aggregates for the app) |
| `reports/persistence_study.md` | The study, with tables, figure and limitations |

## Findings so far (Serie A 2014/15 - 2024/25, 170 consecutive-season team pairs)

- Defence is persistent: last season's goals conceded per match (relative to the league)
  explain a large share of next season's.
- xG conceded predicts next season slightly better than goals conceded
  (error 0.236 vs 0.245 goals per match), but **the difference is not statistically
  distinguishable from noise** at this sample size.
- In a joint model, about 28% of the gap between goals and xG conceded carries into the
  next season (95% interval 3%-54%): part of it persists, part reverts.

Full numbers, figure and caveats: [`reports/persistence_study.md`](reports/persistence_study.md).

## Status and limits

- **Data coverage.** The shot data comes from a public dump of Understat data distributed by
  the `worldfootballR` project. It covers 2014/15 - 2024/25 (2024/25 has 374 of 380 matches)
  and stops in September 2025, so recent seasons are **not** included. The raw data is not
  redistributed here; credit for it goes to Understat and `worldfootballR`.
- Understat was unavailable when this was built and FotMob rejects scripted requests, so
  `fotmob.py` and `scripts/probe_fotmob.py` are experimental and currently do not work.
- Recent seasons come from a FotMob export produced with a third-party Apify actor, read by
  `fotmob_apify.py`. The adapter is verified on one real match (shot counts, xG and xGOT match
  the match's own statistics) but own goals are not handled yet. FotMob and Understat use
  different xG models, so the two sources are never mixed in one comparison.
- Next: ingest 2025/26 and 2026/27 through the FotMob adapter, apply the decomposition to
  current teams; Streamlit app; deployment.

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/Mac: source .venv/bin/activate
pip install -e ".[dev]"
pytest
# place the dump at data/raw/serie_a_shots.rds, then:
python scripts/build_dataset.py data/raw/serie_a_shots.rds
python scripts/run_persistence_study.py
python scripts/export_team_table.py
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

The demo reads `app/data/team_season_defense.csv`, a team-season aggregate derived from the
Understat data. It is git-ignored by default; whether to publish it (for example to deploy the
app) is a decision about third-party data terms, not a technical one.

## Assistant (experimental)

A language model answers questions such as *"Why did Inter concede fewer goals in 2023/24 than
in 2022/23?"* by calling the functions above. It never computes or remembers a number: tools
return the figures, and a tool that fails returns an error the model can read (for example the
list of valid teams) instead of crashing. Questions the data cannot answer (a season after
2024/25, a team outside Serie A, "who wins the title?") should be declined, and the
evaluation checks that too.

```bash
ollama pull qwen2.5:7b                      # any Ollama model with tool calling works
python scripts/ask_assistant.py "Why did Inter concede fewer goals in 2023/24 than in 2022/23?"
python scripts/eval_assistant.py --model qwen2.5:7b --out docs/assistant_eval.md
```

The evaluation is 12 questions with ground truth computed from the data, scored separately on
tool use (right tool, right team and seasons) and on the final answer (right numbers or names,
or a refusal). It is one run at temperature 0 and shows whether tool calling works here, not
how good the model is in general. The tests run without a model: a scripted client checks the
tools, the loop and the scoring (a perfect client scores 12/12, a wrong or lazy one does not).
No evaluation results are reported in this repository until I have run it.

## Docker

```bash
docker build -t defense-lab .
docker run --rm -p 8501:8501 -v "${PWD}/app/data:/app/app/data:ro" defense-lab
```

Then open http://localhost:8501. The image contains code only: no data is baked in. The
folder `app/data` (created by `scripts/export_team_table.py`) is mounted at run time. Without
it the app starts and shows a message explaining what is missing. CI builds the image and
checks that the server comes up.

## Data and publication

No third-party data is committed to this repository, and the Docker image contains none.
There is no public live demo yet: the app needs team-season aggregates derived from Understat
data, and I have not confirmed that publishing them is allowed. Until I do, the demo runs
locally or in Docker from data you generate yourself.
