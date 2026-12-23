# Electricity Usage Analysis

## Project Overview
Streamlit app analyzing home electricity usage before/after heat pump and heat pump water heater installations. Uses Bayesian modeling (PyMC) to quantify efficiency gains as a function of temperature.

## Tech Stack
- Python 3.12, managed with `uv`
- Streamlit for the web app
- Plotly for interactive charts (not matplotlib in the app)
- PyMC 5.x / ArviZ <1.0.0 for Bayesian modeling (ArviZ 1.0 breaks PyMC compatibility)
- Pandas for data manipulation
- Open-Meteo API for temperature data (free, no key)

## Project Structure
- `src/` — pure logic, no Streamlit dependency (testable independently)
  - `src/data/` — loader.py, cleaning.py, temperature_api.py, schemas.py
  - `src/analysis/` — daily_usage.py, cost.py, events.py
  - `src/models/` — signature.py (numpy: inputs, degree-day tables, predictions; no PyMC), energy_model.py (the one PyMC model)
  - `src/analysis/savings.py` — normal-year degree-days, per-install savings/payback with intervals, counterfactual cumulative savings
  - `src/viz/` — plots.py (dashboard), model_plots.py (energy signature, PPC, counterfactual, trace)
- `app/` — Streamlit UI code only
  - `app/main.py` — entry point with tabs (Dashboard, Bayesian Modeling)
  - `app/pages/` — dashboard.py, modeling.py (tab content, NOT Streamlit multipage)
  - `app/components/` — sidebar.py, kpi_cards.py
- `data/raw/` — user-uploaded CSVs (gitignored)
- `data/processed/` — cached parquet files (gitignored)
- `data/events.json` — equipment install events (tracked in git)
- `tests/` — pytest; `tests/synthetic.py` generates a house with known parameters for recovery tests
- `notebooks/` — original Jupyter notebook (reference only)
- `.streamlit/config.toml` — Streamlit config (headless, no sidebar nav)

## Data Formats
- **PGN CSV**: columns TYPE, DATE, START TIME, END TIME, USAGE (kWh), COST ($-prefixed string), NOTES. 15-min intervals.
- **NASA POWER CSV**: columns YEAR, MO, DY, T2M (Celsius). Sentinel -999.0 = missing.
- **Open-Meteo API**: returns daily temperature_2m_mean in Celsius as JSON.

## Key Constants
- Location: lat=45.47, lon=-122.72 (Portland, OR area)
- Default setpoint: 60F
- Electricity rate: ~$0.157/kWh (derived from data, user-overridable)

## The model (src/models/energy_model.py)
One model, long format (one row per day), all periods at once:
- `HDD_d(tau) = mean_h max(0, tau - T_h)`, `CDD_d` likewise; hourly temps when available (Open-Meteo), daily mean otherwise
- `mu_d = base[p] + k_heat[p]*HDD_d + k_cool[p]*CDD_d`; `usage ~ StudentT(nu, mu, sigma[p]*sqrt(mu/mean_usage))`
- `tau` (balance point) estimated and shared across periods; installs change slopes and baseload
- HDD/CDD are tabulated on a 0.25F tau grid and linearly interpolated inside the model (exact up to grid error, O(days) per gradient)
- Savings: posterior draws x normal-year degree-days (10-year Open-Meteo hourly normal, fallback: the data's own weather). Install k is credited annual(period k-1) - annual(period k)
- Old notebook-era numbers for reference: baseline k_heat ~2.2, after heat pump ~0.7 kWh/F-day

## Conventions
- Use `uv run` to execute commands
- Venv at `.venv/` (shared with worktrees)
- Tests: `uv run pytest` (~15s, includes a parameter-recovery fit)
- All viz in app uses Plotly, not matplotlib
- Period ordering: "Baseline" always first, then "After {event}" in date order. Use `src.data.cleaning.period_order`, never `sorted()` (alphabetical puts Baseline last)
- Plotly vlines on subplots: use add_shape + add_annotation, NOT add_vline (broken with make_subplots)

## Gotchas
- ArviZ 1.0.0 removed InferenceData from top-level namespace — pin `arviz<1.0.0`
- Plotly `add_vline` with `annotation_text` on `make_subplots` causes TypeError — use shapes instead
- Streamlit auto-detects `app/pages/` as multipage — disable with `showSidebarNavigation = false`
- numpy bool (np.True_) is not Python bool — use `==` not `is` in assertions
- The simple before/after savings comparison is confounded by weather — once the energy model is fit, the dashboard switches to weather-normalized per-install savings with intervals
- Event costs in data/events.json must load as floats (`load_events` coerces); Streamlit's number_input raises on str or mixed int/float

## Running
```bash
uv run streamlit run app/main.py
uv run pytest
uv run pytest tests/test_energy_model.py  # recovery test only
```

## Deployment (Streamlit Community Cloud)
- Entry point: `app/main.py`
- Python version: `.python-version` (3.12)
- Dependencies: `requirements.txt` (mirrors `pyproject.toml` `[project.dependencies]` — keep in sync)
- PyMC builds on Cloud free tier but MCMC sampling can OOM (~1GB limit). The dashboard, cost analysis, and degree-day blocks work fully without sampling; modeling tab degrades gracefully if PyMC is missing or sampling fails.
- No persistent storage on Cloud: `data/raw/` is empty in the deployed app, so visitors must upload their own PGN CSVs via the sidebar widget (or we commit demo data under `data/demo/` and have the sidebar fall back to it).
- `STREAMLIT_DISABLE_MODELING=1` env var forces the modeling tab into "disabled on Cloud" mode without needing PyMC to fail; set this in the Cloud app's secrets/env if you want to skip the sampling path entirely.
