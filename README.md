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
| 2 | Models: Isolation Forest baseline, XGBoost, Wide & Deep CNN, metrics ([results](reports/RESULTS.md)) | done |
| 3 | Explanations (SHAP to sentences), theft type classifier ([report](reports/EXPLAIN.md)) | done |
| 4 | Simulated Bengaluru area, energy balance + fusion, FastAPI backend ([report](reports/SIMULATION.md)) | done |
| 5 | Dashboard (React + Leaflet map), PDF reports, notifications, BESCOM bill estimate | done |
| 6 | Learning from inspector verdicts, size-fairness check ([report](reports/FEEDBACK.md)) | done |

## Quick start

```bash
pip install -r requirements.txt
bash scripts/00_download_sgcc.sh        # ~50 MB download, rebuilds data/raw/sgcc_data.csv
python scripts/01_prepare_sgcc.py       # clean + customer-level split
python scripts/02_build_synthetic.py    # inject theft types and benign occasions
python scripts/03_plot_examples.py      # sanity-check figure
python scripts/10_train_eval.py         # train + evaluate all models (~4 min on CPU)
python scripts/11_results_report.py     # write reports/RESULTS.md
python scripts/20_explain_and_type.py   # reasons per alert + theft type classifier
python scripts/12_train_live_model.py --size-neutral   # live model on partial histories, ignores household size
python scripts/30_simulate.py           # simulated Bengaluru area + energy balance + fusion
python scripts/40_build_db.py           # precompute the replay, create data/ptd.db and demo users
python scripts/41_replay_report.py      # replay the year through the backend, report alerts
python scripts/50_feedback_loop.py      # inspector feedback trial on real data + size check
python scripts/51_feedback_replay.py    # the same loop inside the dashboard replay
cd frontend && npm install && npm run build && cd ..   # build the dashboard (Node 18+)
PYTHONPATH=src uvicorn ptd.api.app:app --reload   # dashboard + API on http://localhost:8000 (API docs at /docs)
python -m pytest -q
```

## Layout

```
src/ptd/data/sgcc.py       load, clean, split SGCC
src/ptd/data/inject.py     6 theft types + party / vacation / festival scenarios
src/ptd/data/calendar.py   holiday calendar features
src/ptd/features.py        theft-shaped features with plain-English names
src/ptd/metrics.py         AUC, PR-AUC, MAP@k, precision/recall, false alarm rate
src/ptd/models/cnn.py      Wide & Deep CNN on the 52 x 7 weekly matrix
src/ptd/explain.py         TreeSHAP reasons turned into sentences, risk bands
src/ptd/sim/area.py        simulated transformers, line segments, houses, hooks and occasions
src/ptd/balance.py         energy-balance leak detection and fusion with the ML score
src/ptd/api/               FastAPI backend: auth, replay engine, alerts, notifications, Telegram, PDF reports
src/ptd/feedback.py        retraining from inspector verdicts (base model score + verdicts)
src/ptd/live.py            causal house alert rule used by the replay
src/ptd/billing.py         BESCOM bill estimate from config/tariff_*.json, Gruha Jyothi rules
frontend/                  React + Vite dashboard (Leaflet map, Recharts charts)
scripts/                   numbered pipeline steps
tests/                     unit tests
reports/                   data report and figures
data/                      raw and processed data (not in git)
```

## Using the dashboard

Log in as **admin** and press **Play** (or **+1 week**) to replay the simulated year. Alerts, line leaks and
notifications appear as the days go by. Inspectors see only their zone and can mark alerts as confirmed or false
alarm. A home found OK is not alerted again for 13 weeks unless its score jumps, and an admin can press
**Retrain from verdicts** on the Model performance page to re-score the weeks still to come. Households see their own usage, a bill estimate from the official tariff, PDF downloads, a link to pay on
BESCOM's site, and an anonymous "report theft" form. Households never receive theft alerts.

For development: run uvicorn as above and `cd frontend && npm run dev` (Vite proxies /api to port 8000).

## Demo logins (change before any real use)

| Role | Username | Password |
|---|---|---|
| Admin | admin | admin123 |
| Inspector (zone TF1..TF4) | inspector1 .. inspector4 | inspect123 |
| Consumer | c-TF1-S1-H01 (any house id) | consumer123 |

Optional environment: `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` for Telegram alerts,
`PTD_INGEST_KEY` to accept real meter readings on `POST /api/ingest`.

See [reports/DATA.md](reports/DATA.md) for the data decisions and numbers.
