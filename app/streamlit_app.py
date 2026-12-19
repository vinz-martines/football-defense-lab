"""Streamlit demo: why did a team concede more (or fewer) goals than the season before?

Run locally:   streamlit run app/streamlit_app.py
Data: app/data/team_season_defense.csv (aggregates only), or built from data/processed/ if
that file is missing. See README for how to create it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from defense_lab.defense import team_season_defense
from defense_lab.forecast import forecast_next
from defense_lab.story import all_changes, explain, season_label

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREY = "#257de0", "#c2c2c2"
MIN_MATCHES = 30


@st.cache_data
def load_table() -> pd.DataFrame:
    csv = ROOT / "app" / "data" / "team_season_defense.csv"
    if csv.exists():
        return pd.read_csv(csv)
    shots = pd.read_parquet(ROOT / "data" / "processed" / "shots.parquet")
    matches = pd.read_parquet(ROOT / "data" / "processed" / "matches.parquet")
    return team_season_defense(shots, matches)


@st.cache_data
def load_context(table: pd.DataFrame) -> pd.DataFrame:
    return all_changes(table, MIN_MATCHES)


def factor_chart(d: dict) -> plt.Figure:
    labels = ["Shots conceded\n(volume)", "xG per shot\n(quality)", "Goals vs xG\n(conversion)"]
    values = [d["volume"], d["quality"], d["conversion"]]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    bars = ax.bar(labels, values, color=[BLUE, BLUE, GREY], width=0.55)
    ax.axhline(0, color="#555555", linewidth=0.8)
    for bar, v in zip(bars, values, strict=True):
        ax.annotate(f"x{np.exp(v):.2f}", (bar.get_x() + bar.get_width() / 2, v),
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=10,
                    xytext=(0, 4 if v >= 0 else -4), textcoords="offset points")
    ax.set_ylabel("Log change (terms add up)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.25)
    fig.tight_layout()
    return fig


def forecast_panel(table: pd.DataFrame, team: str, season: int) -> None:
    """Where goals conceded tend to go next season, from last season's xG conceded."""
    f = forecast_next(table, team, season, MIN_MATCHES)
    st.subheader(f"Where is {team} heading in {season_label(season + 1)}?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Expected goals conceded / match", f"{f['pred']:.2f}")
    c2.metric("Rough range", f"{f['low']:.2f} - {f['high']:.2f}")
    if np.isnan(f["actual"]):
        c3.metric("Actual", "not in data")
    else:
        c3.metric("Actual", f"{f['actual']:.2f}", f"{f['actual'] - f['pred']:+.2f} vs forecast",
                  delta_color="off")
    st.write(
        f"In {season_label(season)} {team} conceded {f['xga_pm']:.2f} xG per match against a "
        f"league average of {f['league_xga']:.2f}. Historically about {f['slope']:.0%} of such a "
        "gap carried over to the next season and the rest moved back towards the average "
        f"({f['n_pairs']} team pairs). The league average is assumed to stay at "
        f"{f['league_ga']:.2f} goals per match."
    )
    st.caption(
        "The fit never sees the season it predicts, so past seasons are an honest backtest. "
        "The range is an approximation (+/- 1.96 typical errors) and is wide: use the number "
        "as a tendency, not a prediction of the result."
    )


def main() -> None:
    st.set_page_config(page_title="Why does a team concede?", layout="centered")
    st.title("Why does a team concede?")
    st.caption("Serie A, 2014/15 - 2024/25. Shot-level xG from Understat via worldfootballR.")

    try:
        table = load_table()
    except FileNotFoundError:
        st.error(
            "No data found. Create `app/data/team_season_defense.csv` with "
            "`python scripts/export_team_table.py`, or mount the folder when running Docker "
            "(see the README)."
        )
        return
    ok = table[table["matches"] >= MIN_MATCHES]
    teams = sorted(ok["team"].unique())
    team = st.sidebar.selectbox("Team", teams, index=teams.index("Inter") if "Inter" in teams else 0)
    seasons = sorted(ok[ok["team"] == team]["season"])
    pairs = [s for s in seasons if s + 1 in seasons]
    if not pairs:
        st.warning("This team has no two consecutive full seasons in the data.")
        return
    start = st.sidebar.selectbox(
        "Season change", pairs, index=len(pairs) - 1,
        format_func=lambda s: f"{season_label(s)} -> {season_label(s + 1)}",
    )

    d = explain(table, team, start, start + 1, context=load_context(table))
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Goals conceded / match {season_label(start)}", f"{d['ga_pm_from']:.2f}")
    c2.metric(f"{season_label(start + 1)}", f"{d['ga_pm_to']:.2f}", f"{d['pct_change']:+.0%}",
              delta_color="inverse")
    c3.metric("Noise check (z)", f"{d['z_conversion']:+.1f}")

    st.pyplot(factor_chart(d))
    for line in d["lines"]:
        st.write(line)
    forecast_panel(table, team, start + 1)

    with st.expander("How to read this, and what it cannot tell you"):
        st.markdown(
            "- Goals conceded per match = shots conceded x xG per shot x (goals / xG). "
            "The three terms are an exact identity, not a model.\n"
            "- *Conversion* collects everything the xG model does not see: goalkeeper, "
            "finishing, luck, own goals, and flaws in the xG model itself.\n"
            "- z is a rough Poisson estimate of how large the conversion change is relative "
            "to noise. It is an approximation.\n"
            "- A decomposition describes what changed. It does not prove why. In the "
            "persistence study of this project, xG-based numbers predicted next season's "
            "goals conceded about as well as goals did (the difference was within noise).\n"
            "- xG models differ between providers. Never compare numbers across sources."
        )


main()
