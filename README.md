# SpoilGuard: Uncertainty-Aware Spoilage Prediction and Intelligent Routing System for Cold-Chain Logistics

An end-to-end uncertainty-aware spoilage prediction and intelligent routing system for cold-chain logistics. **SpoilGuard** combines an **LSTM + Monte Carlo (MC) Dropout** predictor, a **two-layer sensor-fault detector**, a **confidence-weighted decision engine stabilized with asymmetric hysteresis (`M=2, K=2`)**, and **capacity-aware A\* warehouse rerouting** — deployed with a Flask REST/WebSocket API, PostgreSQL database, and 8-page React dashboard.

> **Full research write-up:** [`docs/RESEARCH_WRITEUP.md`](docs/RESEARCH_WRITEUP.md) · **Evaluation report:** [`docs/evaluation_report.md`](docs/evaluation_report.md) · **Experiment guide:** [`ml/src/README_experiments.md`](ml/src/README_experiments.md)

---

## Why SpoilGuard?

Most cold-chain monitoring tools are **reactive** (alerting only after temperature limits are breached) and output a **single deterministic risk score** without indicating how confident the model is. Reacting blindly to noisy predictions also causes trucks to flip repeatedly between routes.

**SpoilGuard** solves this by gating logistics actions on both **predicted spoilage risk** ($\rho$) and **predictive uncertainty** ($\kappa$):
1. **Broken sensors are filtered out first** before the AI model ever runs.
2. **Automatic rerouting triggers only when risk is high AND model uncertainty is low**, while uncertain high-risk cases escalate to operator alerts (`WARN` / `MONITOR`).
3. **Asymmetric hysteresis (`M=2, K=2`)** eliminates route oscillation on noisy sensor streams.
4. **Batched pre-compiled MC Dropout (`mc_dropout_predict_fast`)** cuts live `/api/predict` latency by **~75×** (`1,855 ms → 24.76 ms` median).

---

## System Architecture

```mermaid
flowchart TD
    S["IoT Sensors / Simulator\n(Temp, Humidity, Light, CO2)"] -->|"POST /api/sensor-data"| F["Two-Layer Fault Detector\n(Bounds + >=3 Stuck + Isolation Forest)"]
    F -->|"Fault Flagged"| SF["FLAG_SENSOR_FAULT\n(Skip Prediction)"]
    F -->|"Valid Reading"| W["12-Step Sliding Window\n(16 Standardized Features)"]
    W -->|"POST /api/predict"| MC["Batched LSTM + MC Dropout\n(30 Passes -> Mean Risk & Std Unc.)"]
    MC --> DE["Decision Engine + Hysteresis\n(M=2 Entry, K=2 Exit)"]
    DE -->|"NORMAL / MONITOR / WARN"| DB[("PostgreSQL\n8 Indexed Tables")]
    DE -->|"HIGH Risk & LOW Unc."| RT["A* Routing Engine\n(25 Hubs, Open & Free Warehouses)"]
    RT -->|"Fallback to WARN if Full"| DB
    SF --> DB
    DB <-->|"REST + Socket.IO"| UI["React Operator Dashboard\n(8 Live Pages + Fleet Map)"]
```

### Stage-by-Stage Flow
1. **Ingestion & Fault Pre-Screening (`/api/sensor-data`):** Checks physical plausibility (`[-25, 60]°C`, `[0, 100]%` humidity, non-negative light/CO₂), frozen sensors (`≥ 3` identical temperatures), and `temp_jump_zscore` via Isolation Forest before persisting to PostgreSQL.
2. **Batched MC Dropout Inference (`/api/predict`):** Skips prediction if the latest reading is a fault. Otherwise builds the latest `12`-step (`2-hour`) window (`16` features), tiles it `30×` into a single pre-compiled TensorFlow batch (`LSTM(64)–Dropout(0.3)–LSTM(32)–Dropout(0.3)–Dense(16)–Dropout(0.3)–Dense(1)`), and returns mean risk ($\rho$) and spread ($\kappa$).
3. **Decision Engine & Hysteresis (`M=2, K=2`):**
   | Risk \ Uncertainty | LOW (`<= 0.0014`) | MEDIUM | HIGH (`>= 0.0254`) |
   |---|---|---|---|
   | **HIGH (`>= 0.60`)** | `REROUTE` | `WARN` | `MONITOR` |
   | **MEDIUM (`0.40–0.60`)** | `WARN` | `MONITOR` | `MONITOR` |
   | **LOW (`< 0.40`)** | `NORMAL` | `NORMAL` | `NORMAL` |
   - Requires **`M=2` consecutive** confident high-risk readings to enter `REROUTE`, ignores noisy $\kappa$ once rerouting, and requires **`K=2` consecutive** readings with `risk < 0.60` to exit (faults hold state).
4. **Capacity-Aware A\* Routing:** Filters the 8 cold-storage warehouses for `is_available = True` and `storage_capacity >= 1`, computes the shortest path over the 25-hub haversine network using A\* (`40–60%` fewer explored nodes than Dijkstra), and falls back to `WARN` if none are eligible.
5. **Persistence & Live UI:** Saves readings, predictions, alerts, routes, and events across 8 PostgreSQL tables and streams updates via Socket.IO to the 8-page React dashboard (`Overview`, `FleetMap`, `ShipmentDetails`, `Warehouses`, `Analytics`, `ModelInsights`, `Alerts`, `Login`).

---

## Key Results

### Model Performance & Diagnostics (`120` Held-Out Test Shipments)
| Model | Test RMSE | Test Accuracy | Test ROC-AUC |
|---|---|---|---|
| Linear Regression | `0.2299` | `90.4%` | `0.9203` |
| Random Forest | `0.0276` | `99.3%` | `0.9995` |
| Gradient Boosting | `0.0318` | `99.2%` | `0.9996` |
| XGBoost (current-step row) | `0.0215` | `99.5%` | `0.9998` |
| XGBoost (same 12-step windows) | `0.0314` | `99.2%` | `0.9996` |
| **LSTM (Deployed)** | **`0.0265`** | **`99.6%`** | **`0.9996`** |

- **No overfitting or leakage:** Train/val/test accuracy is `99.62% / 99.73% / 99.59%`; 5-seed accuracy is `99.53 ± 0.17%` (`99.47 ± 0.12%` without synthetic delay/distance); permuted-label control drops to `73.3%`.
- **Forecasting & noise robustness:** At `120 min` ahead, LSTM (`91.1%`) and XGBoost (`91.5%`) beat persistence (`86.6%`). Under strong sensor noise ($\sigma=1.0$), LSTM outperforms XGBoost (`72.8%` vs. `67.5%`).

### Calibration, Hysteresis, Noise Resilience & Live Speed
| Metric / Experiment | Outcome |
|---|---|
| **Real-data validation (`8,115` lab rows)** | `NORMAL`: **`0.24%`** Bad vs. `MONITOR` `98.4%`, `WARN` `99.8%`, `REROUTE` **`100.0%`** Bad |
| **MC Dropout calibration (`N=30`)** | `98.7%` 95%-interval coverage (vs. `36.0%` 5-model deep ensemble); ECE `0.0594 → 0.004` via temperature scaling |
| **Sensor anomaly detection** | `91.3%` recall (`63/69` faults); `16.9% → 51.2%` precision (`309 → 60` false positives) via `temp_jump_zscore` |
| **Hysteresis stability (`M=2, K=2`)** | Route flips cut **14×** (`3.40 → 0.25`/shipment), route calls `214 → 30`; `0.51` auto-recall with **`100%` alert coverage** |
| **Noisy-sensor protection ($\sigma=1.0$)** | False reroutes cut from `49.4%` (`16.49` flips) to **`2.1%` (`0.29` flips)** |
| **Routing efficiency (`15` queries)** | Dijkstra vs. A\*: `15/15` identical paths, A\* explores **`40–60%` fewer nodes** |
| **Live `/api/predict` optimization** | Median latency **`1,855 ms → 24.76 ms`** (**~75× faster**; `28.48 ms` p95); throughput **`0.52 → 35.15 req/s`** |

---

## Tech Stack & Repository Structure

- **ML & Data:** Python (`3.12`/`3.13`), TensorFlow/Keras, Scikit-learn, XGBoost, Pandas, NumPy, SciPy, NetworkX
- **Backend:** Flask, Flask-SocketIO, Flask-SQLAlchemy, Alembic, PostgreSQL 16, PyJWT, Gunicorn, Swagger/OpenAPI
- **Frontend:** React 19, Vite, React-Leaflet, Recharts, Socket.IO-client, Vitest + React Testing Library
- **Infra:** Docker Compose, GitHub Actions CI

```text
backend/       Flask REST/WebSocket API, SQLAlchemy models, Alembic migrations, decision/routing services, tests
ml/            Data cleaning, trajectory simulation, training, MC Dropout, revision & benchmark scripts, tests
frontend/      React + Vite live dashboard (8 pages)
data/          Raw Mendeley dataset + cleaned/simulated trajectories & 25-hub transport graph
docs/          ER diagram, calibration plots, milestone write-ups, JSON results, RESEARCH_WRITEUP.md
scripts/       Multi-threaded concurrent IoT simulator
.github/       CI workflow (backend/ML pytest + frontend Vitest & build)
docker-compose.yml
```

---

## Quick Start

### Option 1: Docker Compose
```bash
git clone <this-repo>
cd coldchain-solo
docker-compose up --build
```
- **Dashboard:** http://localhost:3000 (Login: `admin` / `admin123`)
- **Backend Health:** http://localhost:5000/api/health
- **Swagger API Docs:** http://localhost:5000/api/docs

### Option 2: Local Development (No Docker)
**1. Backend** (requires PostgreSQL running and `backend/.env` configured with `DATABASE_URL` and `JWT_SECRET`):
```bash
cd backend
python3 -m venv venv && source venv/bin/activate   # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
alembic upgrade head
python seed.py
python run.py
```

**2. Frontend:**
```bash
cd frontend
npm install
npm run dev
```

**3. Live IoT Simulator** (streams 6 concurrent shipments — 3 stable, 2 degrading, 1 fault — into the live API):
```bash
cd backend && source venv/bin/activate   # Windows: .\venv\Scripts\activate
python ../scripts/iot_simulator.py
```

---

## Running Tests & Experiments

```bash
# Backend (37 tests) & ML Pipeline (11 tests) from backend/
pytest tests/ -v
pytest ../ml/tests/ -v

# Frontend (6 tests + production build)
cd frontend
npx vitest run
npm run build
```

See [`ml/src/README_experiments.md`](ml/src/README_experiments.md) to re-run individual evaluation, noise, calibration, horizon, or API latency benchmarks (`13`–`24`).

---

## Documentation
- [`docs/RESEARCH_WRITEUP.md`](docs/RESEARCH_WRITEUP.md) — Full system design & evaluation report
- [`docs/evaluation_report.md`](docs/evaluation_report.md) — Consolidated test & benchmark summary
- [`docs/data_dictionary.md`](docs/data_dictionary.md) & [`docs/er_diagram.png`](docs/er_diagram.png) — Database schema & data definitions
- [`docs/mc_dropout_analysis.png`](docs/mc_dropout_analysis.png) — Pass-count ablation & reliability diagram
