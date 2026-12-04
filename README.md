# Power Theft Detection v2

Explainable electricity theft detection on smart meter data, with a simulated
feeder network for localising theft, a dashboard for admins, inspectors and
consumers, and a BESCOM (Karnataka) bill estimator.

This is a rebuild of an earlier mini project (Isolation Forest on simulated
data). The new version uses a real labelled dataset, proper evaluation, theft
type classification, and tells real theft apart from parties, festivals and
vacations.

## Status

| Step | What | Status |
|---|---|---|
| 1 | Data preparation (SGCC) and theft injection | done |
| 2 | Models: Isolation Forest baseline, XGBoost, deep model, metrics | next |
| 3 | Explanations (SHAP to sentences), theft type classifier | planned |
| 4 | Meter/feeder simulator, backend (FastAPI), energy balance + fusion | planned |
| 5 | Dashboard (React + Leaflet map), PDF reports, notifications | planned |
| 6 | Inspector feedback loop, context features | planned |

## Quick start

```bash
pip install -r requirements.txt
bash scripts/00_download_sgcc.sh        # ~50 MB download, rebuilds data/raw/sgcc_data.csv
python scripts/01_prepare_sgcc.py       # clean + customer-level split
python scripts/02_build_synthetic.py    # inject theft types and benign occasions
python scripts/03_plot_examples.py      # sanity-check figure
python -m pytest -q
```

## Layout

```
src/ptd/data/sgcc.py       load, clean, split SGCC
src/ptd/data/inject.py     6 theft types + party / vacation / festival scenarios
src/ptd/data/calendar.py   holiday calendar features
scripts/                   numbered pipeline steps
tests/                     unit tests
reports/                   data report and figures
data/                      raw and processed data (not in git)
```

See [reports/DATA.md](reports/DATA.md) for the data decisions and numbers.
