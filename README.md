# SpoilGuard: Uncertainty-Aware Spoilage Prediction and Intelligent Routing System for Cold-Chain Logistics

A software digital twin for cold-chain logistics: LSTM + Monte Carlo Dropout
spoilage risk prediction, sensor-fault detection, a risk/uncertainty
decision engine, and automatic Dijkstra/A* rerouting to available cold
storage — built solo, end to end, with every milestone verified by real
execution rather than left as untested scaffolding.

**Full write-up:** [`docs/RESEARCH_WRITEUP.md`](docs/RESEARCH_WRITEUP.md)
**Evaluation report:** [`docs/evaluation_report.md`](docs/evaluation_report.md)

## Quick Start (Docker Compose)

```bash
git clone <this-repo>
cd coldchain-digital-twin
docker-compose up --build
```

- Backend: http://localhost:5000/api/health
- API docs (Swagger): http://localhost:5000/api/docs
- Frontend: http://localhost:3000
- Login: `admin` / `admin123`

## Quick Start (local dev, no Docker)

**Backend:**
```bash
cd backend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# start Postgres, create a coldchain_app/coldchain_db user+database
alembic upgrade head
python seed.py
python run.py
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev
```

**IoT simulator** (once the backend is running):
```bash
cd backend && source venv/bin/activate
python ../scripts/iot_simulator.py
```

## Running the tests

```bash
# Backend + ML
cd backend && source venv/bin/activate
pytest tests/ -v
pytest ../ml/tests/ -v

# Frontend
cd frontend
npx vitest run
```

## Repository Structure
```
backend/       Flask API, SQLAlchemy models, Alembic migrations, tests
ml/            Data pipeline, model training, MC Dropout, tests
frontend/      React + Vite dashboard
data/          Raw + processed datasets
docs/          Data dictionary, ER diagram, all milestone write-ups, research write-up
scripts/       IoT simulator
.github/       CI workflow
docker-compose.yml
```

## Key Results (see docs/ for full detail)
- Real Mendeley fruit-spoilage dataset cleaned (found and fixed a label-casing bug)
- LSTM: 99.6% accuracy, 0.9996 ROC-AUC on held-out test data
- MC Dropout calibration: ECE = 0.0594, N=30 passes (ablation-justified)
- Sensor anomaly detection: 91.3% recall, improved from 17%→51% precision
  after diagnosing a real false-positive cause
- Dijkstra vs A*: 100% path agreement, A* exploring 40-60% fewer nodes
- 49/49 tests passing across 3 frameworks
