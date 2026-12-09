# Game Telemetry Churn & Engagement Prediction Pipeline

End-to-end data engineering and applied machine learning pipeline predicting 7-day player churn (D4-D10) and expected engagement from early gameplay telemetry (D0-D3) using the public *Flood-It!* Firebase event dataset.

## Architecture

`Raw Event CSV (1.05M rows)` -> `Python Chunked ETL (COPY)` -> `PostgreSQL (raw.game_events)` -> `SQL Feature Store (features.user_d3_signals)` -> `LightGBM + Platt Calibration + SHAP` -> `FastAPI + Docker Compose`

## Methodology & Leakage Prevention

- **Censoring Filter:** Excluded pre-existing users (installed before window start) and right-censored users without a complete 10-day observation window (512 clean cohort users, 72.5% churn rate).
- **Strict Window Separation:** Features are aggregated strictly from `[D0, D3)` via PostgreSQL CTEs and Window Functions (`LAG` 30-minute sessionization, `ROW_NUMBER`); targets are derived from `[D4, D10)`.
- **Temporal Split:** Chronological 80/20 split ordered by `install_ts` (Train: 409, Test: 103) instead of random splitting.

## Model Performance (Temporal Test Set)

| Model | PR-AUC | ROC-AUC | Brier Score |
|---|---|---|---|
| Baseline (Logistic Regression) | 0.8497 | 0.7190 | 0.1676 |
| LightGBM (Raw) | 0.8746 | 0.7312 | 0.1694 |
| **LightGBM (Platt Calibrated)** | **0.8842** | **0.7500** | **0.1681** |

- **Top SHAP Churn Drivers:** `events_day1_2`, `hours_since_last_event_d3`, `os_UNKNOWN`, `complete_rate_d3`, `levels_started_d3`.
- **Known Limitations:** Retained engagement regression (`log1p` LightGBM) has high MAE (`1247.1s`, `n=28` retained test users) due to heavy right-skew and small retained sample size. `os_UNKNOWN` carries signal likely reflecting SDK/device logging gaps rather than player intent.

## Quickstart

1. Copy environment variables:
   ```bash
   cp .env.example .env
   ```
2. Start PostgreSQL and FastAPI containers:
   ```bash
   docker compose up --build -d
   ```
3. Run ETL, SQL feature store, and training (with raw CSV in `data/raw/floodit_events.csv`):
   ```bash
   python src/etl/load_raw_events.py
   python src/etl/build_features.py
   python src/models/train.py
   ```
4. Query predictions:
   ```bash
   curl http://localhost:8000/health
   curl http://localhost:8000/predict/<user_pseudo_id>
   ```