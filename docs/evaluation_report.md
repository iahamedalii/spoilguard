# Milestone 12 & Paper Revision: Full Evaluation Report

## Test Suite Summary

| Suite | Tests | Result | Framework |
|---|---|---|---|
| Backend (decision engine + hysteresis, routing, API integration) | 37 | **37 passed** | pytest |
| ML pipeline (data integrity, model artifacts) | 11 | **11 passed** | pytest |
| Frontend (Login page, API service layer) | 6 | **6 passed** | Vitest + React Testing Library |
| **Total** | **54** | **54 passed, 0 failed** | |

**Honest substitution:** Vite's native test runner (Vitest + React Testing Library) is used on the frontend instead of Jest.

Backend tests run against an **isolated in-memory SQLite database** created fresh per test run — they never touch development PostgreSQL data. A regression test (`test_no_duplicate_class_casing`) guards against the `Bad`/`BAD` casing bug fixed in Milestone 2, and five hysteresis tests verify `M=2, K=2` state transitions both in unit tests and through `/api/predict`.

## Model Performance & Diagnostics (Milestone 4 & Revision)

| Model | Test RMSE | Test Accuracy | Test ROC-AUC |
|---|---|---|---|
| Linear Regression | 0.2299 | 90.4% | 0.9203 |
| Random Forest | 0.0276 | 99.3% | 0.9995 |
| Gradient Boosting | 0.0318 | 99.2% | 0.9996 |
| XGBoost (current-step row) | 0.0215 | 99.5% | 0.9998 |
| XGBoost (same 12-step windows) | 0.0314 | 99.2% | 0.9996 |
| **LSTM (deployed)** | **0.0265** | **99.6%** | **0.9996** |

- **Overfitting & leakage diagnostics (`21_label_diagnostics.py`, `16_seeds_leakage_ensemble.py`):** Train/val/test accuracy is `99.62% / 99.73% / 99.59%` (`95%` bootstrap CI: `[99.39%, 99.78%]`); 5-seed accuracy is `99.53 ± 0.17%` (`99.47 ± 0.12%` without delay/distance features); permuted-label control drops to `73.3%`.
- **Forecasting & noise comparison (`19_forecast_horizon.py`, `22_xgboost_vs_lstm.py`):** At `120 min` ahead, LSTM (`91.1%`) and XGBoost (`91.5%`) match closely and outperform persistence (`86.6%`). Under input noise, LSTM is more robust (`82.4%` vs `77.5%` at $\sigma=0.5$; `72.8%` vs `67.5%` at $\sigma=1.0$).

## Uncertainty Quantification & Real-Data Validation (Milestone 5 & Revision)

- **MC Dropout, N=30 passes:** Instability drops ~30% from `N=10→30`, matching `89.9%` of 100-pass reference actions at `<1/3` the cost (`23_mc_dropout_checks.py`).
- **Calibration (`15_calibration_methods.py`, `16_seeds_leakage_ensemble.py`):** Raw ECE `0.0594` drops to `0.004` via temperature scaling ($T=0.036$) and `0.002` via isotonic regression. Spearman correlation with absolute error is `0.88`, and 95%-interval coverage is `98.7%` (vs. `36.0%` for a 5-model deep ensemble).
- **Real-data validation (`20_real_data_validation.py` on `8,115` real lab rows):** `NORMAL` rows are Bad in `0.24%` of cases vs. `100.0%` Bad on `REROUTE`; error rate jumps `37×` from the confident (`0.04%`) to uncertain (`1.37%`) tercile.

## Sensor Anomaly Detection (Milestone 6)

| Metric | Value |
|---|---|
| Precision | 0.5122 |
| Recall | 0.9130 |
| F1 | 0.6562 |

Improved from `16.9%` precision (`309` false positives) to `51.2%` (`60` false positives) via `temp_jump_zscore`. Essential because `43.1%` of fault windows still produced `LOW` LSTM uncertainty.

## Decision Engine, Hysteresis, Routing & Noise Robustness

- **Policy comparison (`13_policy_comparison.py`):** Adding `M=2, K=2` hysteresis to uncertainty gating reduces route flips from `3.40` to **`0.25`** per shipment and route computations from `214` to **`30`**, with `0.51` automatic reroute recall and **`100%` alert coverage** (`MONITOR`/`WARN`/`REROUTE`) on spoiled shipments.
- **Noise robustness (`18_noise_robustness.py`):** At $\sigma=1.0$, false reroutes fall from `49.4%` (`16.49` flips) for risk-only to **`2.1%` (`0.29` flips)** for the full policy.
- **Routing:** Dijkstra and A\* agreed on **15/15 test queries**; A\* explored **40–60% fewer nodes** and filters warehouses by availability and capacity.

## Live API Performance (`24_api_performance.py`, `14_batched_mc_latency.py`)

| Operation / Endpoint | Before Batching | After Batching |
|---|---|---|
| Model inference only (median) | `2,365.5 ms` | **`86.8 ms` eager / `2.97 ms` compiled** |
| **Live `/api/predict` (median / p95)** | `1,855.0 ms` / `1,938.0 ms` | **`24.76 ms` / `28.48 ms`** |
| Live `/api/routing/path` (median) | `1.63 ms` | **`4.97 ms`** |
| Raw PostgreSQL query (median) | `0.12 ms` | **`0.20 ms`** |
| **Concurrent throughput (5 threads)** | `0.52 req/s` | **`35.15 req/s`** |

## Known Limitations
1. Simulated sensor trajectories (`800` shipments), not physical highway IoT streams.
2. Reference-classifier labels (`91.0%` real-data accuracy; weaker transfer across unseen fruit types such as Pineapple `47.6%`).
3. Global uncertainty thresholds (`0.0014 / 0.0254`) vary across produce types (`0.015` Tomato vs `0.125` Orange ECE) and should be recalibrated per produce/domain.
4. `0.51` automatic reroute recall leaves borderline spoiled trips to operator alerts unless paired with an escalation rule.
5. `risk_reduction_pct` in routing is an ETA-based heuristic estimate.
