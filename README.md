# football-defense-lab

Work in progress. Goal: diagnose *why* a team concedes goals (shot volume vs. shot quality vs. variance),
starting from the question "why is Inter conceding more than last season?".

## Status
- [x] Repository skeleton, CI
- [ ] FotMob data ingestion (shotmap with xG / xGOT)
- [ ] Defensive decomposition model with uncertainty
- [ ] Streamlit app

## Development
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

Data source: FotMob (unofficial, public pages). Raw data is not redistributed in this repository.
