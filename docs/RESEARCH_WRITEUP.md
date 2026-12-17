# SpoilGuard: Uncertainty-Aware Spoilage Prediction and Intelligent Routing System for Cold-Chain Logistics
## System Design & Evaluation

---

## 1. Abstract

**SpoilGuard** is an uncertainty-aware spoilage prediction and intelligent routing system for cold-chain logistics. It predicts spoilage risk from sliding windows of environmental sensor data (temperature, humidity, light, CO$_2$) using an LSTM network with Monte Carlo (MC) Dropout (`R = 30` stochastic passes) to estimate both mean spoilage risk ($\rho$) and predictive uncertainty ($\kappa$). A dedicated two-layer anomaly detector screens incoming streams for broken sensors before inference. A confidence-weighted decision engine triggers automatic A\* rerouting to an available cold-storage warehouse only when risk is high (`>= 0.60`) and uncertainty is low (`<= 0.0014`), stabilized by an asymmetric hysteresis rule (`M=2` consecutive readings to enter, `K=2` safe readings to exit). The full stack — data pipeline, PostgreSQL database, ML models, decision and hysteresis logic, A\* routing, a Flask REST/WebSocket API with batched MC Dropout inference (`24.76 ms` median latency, `35.15 req/s`), an IoT simulator, and an 8-page React dashboard — was built and verified end to end. Across simulated shipment trajectories and direct validation on `8,115` real lab-measured snapshots, SpoilGuard achieves calibrated uncertainty (`98.7%` 95%-interval coverage), strong noise resilience (`49.4%` → `2.1%` false reroutes at $\sigma=1.0$), stable routing (`3.40` → `0.25` flips/shipment), and consistency with real spoilage labels (`100.0%` spoiled on `REROUTE` vs. `0.24%` on `NORMAL`).

## 2. System Architecture

### 2.1 Components
- **Data pipeline:** Cleans real lab-measured spoilage snapshots (`10,995` → `8,115` rows) and generates simulated shipment trajectories grounded in real healthy baselines and a trained reference classifier.
- **PostgreSQL database:** 8 indexed tables (`shipments`, `sensor_readings`, `predictions`, `warehouses`, `routes`, `alerts`, `shipment_events`, `users`), managed via Alembic migrations.
- **ML module:** LSTM + MC Dropout (`mc_dropout_predict_fast` batched inference) for risk and uncertainty; 4 tabular baselines (Linear Regression, Random Forest, Gradient Boosting, XGBoost); and a rule + Isolation Forest sensor-fault detector.
- **Decision & Routing module:** A 3×3 risk × uncertainty decision matrix with live stateful `M=2, K=2` hysteresis (`decision_engine.py`, `predictions.py`) and Dijkstra/A\* rerouting filtered by warehouse availability and remaining capacity (`routing.py`).
- **Flask REST API + WebSocket:** Request handling, JWT auth, structured JSON logging, pagination, OpenAPI/Swagger docs (`/api/docs`), persistence, and live Socket.IO broadcasts.
- **IoT simulator:** Multi-threaded script (`scripts/iot_simulator.py`) streaming concurrent stable, degrading, and sensor-fault shipments to the live API.
- **React dashboard:** 8-page operator interface (`Overview`, `FleetMap`, `ShipmentDetails`, `Warehouses`, `Analytics`, `ModelInsights`, `Alerts`, `Login`).

### 2.2 End-to-End Data Flow
```text
IoT Simulator / real sensor
   -> POST /api/sensor-data
       -> Sensor Fault Check (rules + Isolation Forest on temp_jump_zscore, before prediction)
       -> writes to sensor_readings (+ fault flag) -> broadcasts over WebSocket
   -> POST /api/predict (skipped if latest reading is flagged as a fault)
       -> Batched LSTM + MC Dropout (N=30 passes, 1 compiled call) -> {spoilage_risk, uncertainty, confidence_level}
       -> writes to predictions
   -> Decision Engine + Asymmetric Hysteresis (M=2 entry, K=2 exit)
       -> risk_level x uncertainty_level -> action (NORMAL | MONITOR | WARN | REROUTE | FLAG_SENSOR_FAULT)
       -> writes to alerts + shipment_events
       -> IF REROUTE: A* routing filtered by warehouse availability/capacity -> writes to routes (falls back to WARN if none free)
   -> Dashboard updates live via WebSocket
```

## 3. Methodology

### 3.1 Data & Simulation
Ground truth comes from a real Mendeley dataset (*"A Multi-Parameter Dataset for Machine Learning Based Fruit Spoilage Prediction in an IoT-Enabled Cold Storage System"*, `10,995` lab-measured readings across Orange, Pineapple, Banana, and Tomato). Cleaning (`01_clean_data.py`) resolved a `Bad`/`BAD` label-casing bug (`711` uppercase vs. `4,617` title-case spoiled rows), column typos (`Light (Fux)`, `CO2 (pmm)`), and `2,880` exact duplicates, leaving **`8,115` unique rows** (`43.7%` Bad).

A Logistic Regression trained on the cleaned real data (`91.0%` accuracy, `0.956` ROC-AUC) serves as the **reference labeling function** for `800` simulated shipment trajectories (`60` timesteps at `10-min` intervals = 10 hours; `70%` stable around real `"Good"` per-fruit baselines, `30%` degrading after a random failure step `10–34`, `8%` with injected stuck-value or `-40°C / 90°C` spike faults). Eight engineered features (`temp_change_rate`, `temp_moving_avg`, `max_temp_exposure`, `time_outside_safe_range_minutes`, `cumulative_thermal_exposure`, `humidity_change_rate`, `delivery_delay_hours`, `distance_remaining_km`) are computed and split chronologically by `shipment_id` (`560` train / `120` val / `120` test) so no shipment ever crosses a split boundary. As an independent physical sanity check (`17_independent_label_check.py`), reference and LSTM risk scores align strongly with a first-order $Q_{10}$ thermal quality-loss index (`~0.505` Spearman correlation; `0.955` AUROC for `>1h` heat damage).

### 3.2 Modeling & Uncertainty
Four baselines (Linear Regression, Random Forest, Gradient Boosting, XGBoost) use 5-fold CV on `train+val` rows and are evaluated on the 120 held-out test shipments; XGBoost was also retrained on the exact same flattened 12-step windows (`192` features) as the LSTM (`22_xgboost_vs_lstm.py`). The LSTM (`LSTM(64)–Dropout(0.3)–LSTM(32)–Dropout(0.3)–Dense(16, ReLU)–Dropout(0.3)–Dense(1, sigmoid)`) uses `12`-step (`2-hour`) sliding windows on the chronological split (`06_prepare_sequences.py`, `07_train_lstm.py`).

At inference, Dropout remains active (`training=True`) across `R = 30` stochastic passes (`mc_dropout.py`); the mean gives spoilage risk ($\rho$) and the standard deviation gives uncertainty ($\kappa$). Pass-count ablation across `R ∈ {10, 30, 50, 100}` justifies `R = 30` (`~30%` drop in uncertainty jitter from `10→30` and `89.6%–89.9%` decision agreement with a 100-pass reference at `<1/3` the cost). To eliminate live API latency bottlenecks, `mc_dropout_predict_fast` tiles the single request window `30×` into one pre-compiled `@tf.function` batch call (`ml_service.py`), warmed up once at server startup.

### 3.3 Sensor Anomaly Detection
Two sequential layers (`09_anomaly_detection.py`, `ml_service.py`): physical plausibility (`T ∈ [-25, 60]°C`, `H ∈ [0, 100]%`, non-negative light/CO$_2$) + stuck-sensor detection (`≥ 3` identical temperatures), followed by an Isolation Forest on `temp_jump_zscore` (step change normalized by recent 5-step rolling std) and `humidity_change_rate`. Replacing raw rate-of-change features with `temp_jump_zscore` raised precision from `16.9%` (`309` false positives) to `51.2%` (`60` false positives) at `91.3%` recall.

### 3.4 Decision Engine, Hysteresis & Routing
Risk thresholds (`0.40 / 0.60`, matching the reliability transition band) and validation-set uncertainty thresholds (`0.0014 / 0.0254`, 33rd/67th percentiles) drive a 3×3 matrix (`decision_engine.py`): `REROUTE` triggers only when Risk is `HIGH` (`≥ 0.60`) and Uncertainty is `LOW` (`≤ 0.0014`). Both the policy simulator (`13_policy_comparison.py`) and live `/api/predict` endpoint (`decision_engine.py`, `predictions.py`) apply **asymmetric hysteresis (`M=2, K=2`)**: entering `REROUTE` requires `2` consecutive confident high-risk readings, exiting requires `2` consecutive readings with `risk < 0.60` (ignoring $\kappa$ once active), and sensor faults maintain the current state. Routing runs **A\*** with a haversine heuristic over a 25-hub graph (`4` nearest neighbors each) and 8 cold-storage warehouses filtered by availability and capacity (`routing.py`), falling back to `WARN` if none are eligible.

## 4. Results

### 4.1 Model Comparison & Label Diagnostics
| Model | Test RMSE | Test Accuracy | Test ROC-AUC |
|---|---|---|---|
| Linear Regression | 0.2299 | 90.4% | 0.9203 |
| Random Forest | 0.0276 | 99.3% | 0.9995 |
| Gradient Boosting | 0.0318 | 99.2% | 0.9996 |
| XGBoost (current-step row) | 0.0215 | 99.5% | 0.9998 |
| XGBoost (same 12-step windows) | 0.0314 | 99.2% | 0.9996 |
| **LSTM (deployed)** | **0.0265** | **99.6%** | **0.9996** |

- **No overfitting or leakage (`21_label_diagnostics.py`, `16_seeds_leakage_ensemble.py`):** Train/val/test accuracy is `99.62% / 99.73% / 99.59%` (`95%` bootstrap CI over 120 shipments: `[99.39%, 99.78%]`). Five-seed accuracy is `99.53 ± 0.17%` (`99.47 ± 0.12%` without `delivery_delay_hours` and `distance_remaining_km`), while a permuted-label control drops to `73.3%` (majority-class share).
- **Label dependency & forecasting horizons (`19_forecast_horizon.py`, `22_xgboost_vs_lstm.py`):** Current-step labels reproduce the reference classifier with `100%` agreement (`99.31%` even with a raw-only non-sequential XGBoost). When forecasting ahead, LSTM and XGBoost match closely (`10 min`: `96.0%` vs `95.7%`; `30 min`: `93.7%` vs `93.6%`; `120 min`: `91.1%` vs `91.5%`, outperforming `86.6%` persistence), while under input noise the LSTM degrades more gracefully (`82.4%` vs `77.5%` at $\sigma=0.5$; `72.8%` vs `67.5%` at $\sigma=1.0$) and provides MC Dropout uncertainty.

### 4.2 Calibration, Uncertainty & Real-Data Validation
- **Calibration (`15_calibration_methods.py`, `16_seeds_leakage_ensemble.py`):** Raw MC Dropout ECE is `0.0594` (step-function reliability diagram; `0.004` after temperature scaling with $T=0.036$, `0.002` with isotonic regression). Uncertainty $\kappa$ correlates strongly with absolute error (Spearman `0.88`), and $\rho \pm 1.96\kappa$ covers the reference risk in `98.7%` of test windows (vs. `36.0%` for a 5-model deep ensemble).
- **Validation on `8,115` real lab snapshots (`20_real_data_validation.py`):** An MC Dropout MLP on real labels reaches `99.5%` accuracy (`0.010` ECE, `0.004` Brier), with error rates increasing `37×` from the low-uncertainty tercile (`0.04%`) to the high-uncertainty tercile (`1.37%`). Applying Algorithm 1's decision matrix directly to real rows produces: `NORMAL` `0.24%` Bad (`n=4,554`), `MONITOR` `98.4%` Bad (`n=1,540`), `WARN` `99.8%` Bad (`n=1,023`), and `REROUTE` `100.0%` Bad (`n=998`).
- **Threshold behavior (`23_mc_dropout_checks.py`):** Per-fruit ECE varies from `0.015` (Tomato) to `0.125` (Orange), and `43.1%` of fault windows show `LOW` $\kappa$, confirming thresholds should be re-derived per produce/domain and preceded by dedicated fault screening.

### 4.3 Decision Engine, Hysteresis, Routing & Noise Robustness
- **Policy comparison (`13_policy_comparison.py`, 120 test shipments, 5 MC runs):**
  - *Risk only:* `128` routes, `1.73` flips/shipment, `0.92` recall, `11 min` delay
  - *Risk + uncertainty:* `214` routes, `3.40` flips/shipment, `0.38` recall, `85 min` delay
  - *Risk + hysteresis:* `75` routes, `0.94` flips/shipment, `0.87` recall, `31 min` delay
  - **Risk + uncertainty + hysteresis (`M=2, K=2`):** **`30` routes, `0.25` flips/shipment**, `0.51` automatic reroute recall, `117 min` delay — while **`100%` of spoiled shipments still receive at least a `MONITOR` alert (`0` delay)** and `52.7%` receive `WARN`/`REROUTE`.
- **Noise robustness (`18_noise_robustness.py`):** At medium noise ($\sigma=0.5$), false reroutes drop from `35.5%` (`11.00` flips) for risk-only to **`1.0%` (`0.26` flips)** for the full policy; at strong noise ($\sigma=1.0$), false reroutes drop from `49.4%` (`16.49` flips) to **`2.1%` (`0.29` flips)**.
- **Routing (`12_test_routing.py`):** Dijkstra and A\* matched on `15/15` shortest paths, with A\* exploring `40–60%` fewer nodes.

### 4.4 Live System Performance (`24_api_performance.py`, `14_batched_mc_latency.py`)
- **Model-level batching (`14_batched_mc_latency.py`):** `2,365.5 ms` (30 sequential calls) → `86.8 ms` (batched eager) → **`2.97 ms`** (compiled `@tf.function`), with `0.0041` mean absolute risk difference.
- **Live Flask + PostgreSQL API (`24_api_performance.py`):** `/api/predict` median latency dropped **~75×** from `1,855 ms` (`0.52 req/s`) to **`24.76 ms`** (`28.48 ms` p95, `41.27 ms` p99) at **`35.15 req/s`** concurrent throughput (`5` threads × `4` requests). `/api/routing/path` runs in `4.97 ms` median and raw PostgreSQL queries in `0.20 ms` median.

### 4.5 Testing & CI
`54` automated tests (`37` backend unit/API/hysteresis tests, `11` ML data/artifact tests, `6` frontend Vitest tests), plus a clean Vite production build and GitHub Actions CI workflow (`.github/workflows/ci.yml`).

## 5. Threats to Validity

1. **Simulated time-series trajectories:** The 800 trajectories are simulated around real per-fruit baselines; validation against physical IoT hardware streams across varied climates remains future work.
2. **Reference-classifier label dependency:** Trajectory labels come from the Logistic Regression trained on real snapshots (`90.8%` 5-fold CV, `99.8%` XGBoost on real rows; transfers poorly to unseen produce like Pineapple `47.6%`), so `99.6%` current-step accuracy measures reproduction of the reference labeler rather than continuous lab spoilage measurements.
3. **Conservative automatic reroute recall (`0.51`):** Confidence gating trades coverage for stability and precision; `100%` of spoiled shipments still receive operator alerts (`MONITOR`/`WARN`), and an automatic escalation rule (`MONITOR → WARN → REROUTE`) is planned future work.
4. **Produce-dependent uncertainty thresholds:** Global validation percentiles (`0.0014 / 0.0254`) vary in conservatism across produce types and should be re-derived per produce/model in production.
5. **Anomaly detector evaluated on two scripted fault modes:** Rules caught all `63` detected faults; the Isolation Forest layer would provide primary value on subtler drift/miscalibration modes not simulated here.
6. **`risk_reduction_pct` in routing is an ETA-based heuristic**, not a re-run of the LSTM risk trajectory along the rerouted path.
7. **Deployment verification:** Docker Compose configuration and startup commands were validated locally; live multi-container execution depends on running Docker in the target environment.

## 6. Conclusion

SpoilGuard integrates an uncertainty-aware LSTM + MC Dropout predictor (`30` passes), two-layer sensor fault screening, confidence-gated decision logic with live `M=2, K=2` hysteresis, capacity-aware A\* rerouting, and batched low-latency serving (`24.76 ms` live `/api/predict`, `35.15 req/s`) inside a full-stack Flask, PostgreSQL, and React prototype. Extensive evaluation — covering baseline and matched-window XGBoost comparisons, overfitting/leakage diagnostics, calibration and real-data validation across `8,115` lab snapshots, noise robustness (`49.4%` → `2.1%` false reroutes), and route stability (`3.40` → `0.25` flips/shipment) — demonstrates both its practical potential as an operator decision-support system and its clearly documented boundaries for real-world deployment.
