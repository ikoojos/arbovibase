# ArboviBase

AI-based surveillance and decision support for dengue, chikungunya and Zika in Brazil.
Postdoctoral project at IARA, ICMC-USP (Design Science Research).

This repository holds the **population layer**: weekly forecasts of cases for every municipality, 1-4 weeks
ahead, with alert levels and explanations, served to a dashboard for health authorities. The clinical layer
(differential diagnosis and the protocol assistant) will be added later.

## How it fits together

```
SINAN yearly files ──► ingest + validation layer (AD2) ──► vintage store (AD8)
                                                               │  counts as known on each date
                                     model registry ◄── train ─┤
                                           │                   ▼
                                           └──────► weekly forecast job ──► forecasts, alerts,
                                                                            explanations, history
                                                                                   │
                                     dashboard (Streamlit) ◄── prediction API (AD7, FastAPI)
```

| Decision | Where |
|---|---|
| AD1 Batch ingestion per SINAN release | `src/arbovibase/pipeline/ingest.py` |
| AD2 Validation layer: schema contract (warn on added fields, fail on missing), code tables, encoding, completeness, reconciliation with published totals | `pipeline/ingest.py` → `data/store/<disease>/quality.json` |
| AD5 Time-aware evaluation (no random splits; inputs as known at each date) | `research/automl_lib.py`, `models/train.py` |
| AD7 Prediction contract | `src/arbovibase/contract.py`, `api/main.py` |
| AD8 Vintage store (what was known on each date) | `pipeline/store.py` |

Only aggregated weekly counts per municipality are stored. Individual SINAN records never leave the
ingestion step.

## Quick start

```bash
pip install -e ".[dev]"
# put SINAN files in data/raw/<disease>/, e.g. data/raw/dengue/DENGBR24.parquet (a file or a folder of parts)
arbovibase ingest   --disease dengue                       # validate and build the store
arbovibase train    --disease dengue --kind lightgbm       # train and activate a model
arbovibase forecast --disease dengue                       # this week's forecasts (or --cutoff 2024-03-10)
uvicorn arbovibase.api.main:app --port 8000                # prediction API (docs at /docs)
streamlit run src/arbovibase/dashboard/app.py              # dashboard on :8501
```

With Docker: `docker compose up api dashboard`, and each week
`docker compose run --rm pipeline weekly`.

Municipality names and the neighbour map (for the GNN) come from IBGE:
`python scripts/fetch_reference.py --neighbours` (needs internet).

## Models

`arbovibase train --kind {persistence, ma4, ewma, snaive, ridge, randomforest, lightgbm}`, with the data
options selected in the AutoML study: `--train-features rt|fin`, `--skip1`, `--history-from`,
`--params '{"n_iter": 400}'`. Intervals come from errors on the last 52 weeks before the training cutoff,
by forecast size. Every model is registered in `models/<disease>/`, and `ACTIVE` names the one the API
serves, so swapping models never changes the dashboard.

The AutoML study (protocol, deviations and code) is in `docs/` and `src/arbovibase/research/`. Its
selected configuration becomes the active model.

## Tests

`pytest` runs the whole chain (ingest, store, train, forecast, API) on synthetic files.

## Status (December 2026)

Working: ingestion and validation, vintage store, training, weekly forecasts, API, dashboard.
Next: activate the AutoML-selected model; municipality names and map; TFT, GNN and state-level ARIMA/ETS
(round 2); scheduling of the weekly job; deployment.
