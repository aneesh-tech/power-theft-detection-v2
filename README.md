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

## Run the dashboard on your computer

You do **not** need the dataset or any training to open the dashboard: a ready-made simulated area
(`demo/`) is in the repo, and the server uses it when `data/` is empty.

**1. Install these once**

- Python 3.11 or 3.12 (on Windows, tick "Add python.exe to PATH" in the installer)
- Node.js 20 LTS or newer (comes with npm)
- Git

Check them in a terminal (PowerShell on Windows, Terminal on Mac): `python --version`, `node --version`, `git --version`.
On Mac, use `python3` wherever this guide says `python`.

**2. Get the code**

```bash
git clone https://github.com/aneesh-tech/power-theft-detection-v2.git
cd power-theft-detection-v2
```

The repo is private, so Git will ask you to sign in to GitHub the first time.

**3. Make a Python environment and install the packages** (one time, a few minutes)

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-app.txt
```

Mac / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-app.txt
```

You'll see `(.venv)` at the start of the prompt when it is active. Activate it again each time you open a new terminal.

**4. Build the dashboard pages** (one time, and again after changing anything in `frontend/`)

```bash
cd frontend
npm install
npm run build
cd ..
```

**5. Start the server** (same command on every system, from the repo folder, with `.venv` active)

```bash
python -m uvicorn --app-dir src ptd.api.app:app --port 8000
```

Leave this terminal open. Stop the server with Ctrl+C.

**6. Open the dashboard:** http://localhost:8000

| Who | Username | Password |
|---|---|---|
| Admin (everything, plus Play / Reset) | admin | admin123 |
| Inspector (sees one transformer zone; inspector1 to inspector4) | inspector1 | inspect123 |
| A household | c-TF1-S1-H01 (any house id, e.g. c-TF3-S2-H07) | consumer123 |

Log in as admin and press **Play** or **+1 week**. The simulated year starts on 3 Nov 2025, so alerts show
up after a few simulated weeks. Press the ↺ button to start the year again.

**Common problems**

| What you see | Fix |
|---|---|
| `python` is not recognised (Windows) | Reinstall Python with "Add to PATH" ticked, or use `py` instead of `python`. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. |
| `ModuleNotFoundError` when starting | The environment is not active (no `(.venv)` in the prompt), or step 3 did not finish. |
| Page says "dashboard has not been built yet" | Do step 4, then restart the server. |
| `address already in use` / port 8000 busy | Use another port: `--port 8010`, then open http://localhost:8010. |
| The map shows houses but no streets | The map tiles come from OpenStreetMap, so you need internet. |
| "database disk image is malformed" | Stop the server, delete `data/ptd.db`, `data/ptd.db-wal` and `data/ptd.db-shm`, start again (a fresh copy of the demo is made). |
| Want a clean start | Same as above: delete the three `data/ptd.db*` files. |

**Optional extras**

- Telegram alerts: set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` before starting the server.
- Rebuilding everything from the real dataset (models, reports, a new simulated area) needs `pip install -r
  requirements.txt` (includes PyTorch) and the full pipeline in **Quick start** below (about 10 minutes).
- While editing the frontend: keep the server running and use `cd frontend && npm run dev`, then open
  http://localhost:5173 (changes appear without rebuilding).

## Quick start (full pipeline from the real dataset)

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
