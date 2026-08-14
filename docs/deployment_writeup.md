# Milestone 15: Deployment (Docker Compose)

## Honest scope note
This sandbox has no Docker daemon, so `docker-compose up` could not be
literally executed and watched here. What **was** verified, for real:
- `requirements.txt` installs cleanly in a fresh venv (tested from scratch)
- Every path referenced in both Dockerfiles exists in the repo (checked programmatically)
- `docker-compose.yml` is valid YAML with correct service/build/path structure
- Alembic now respects `DATABASE_URL` from the environment (was previously
  hardcoded to `localhost`, which would have silently failed against the
  `postgres` service hostname in Compose) — found and fixed during this
  milestone, then re-verified locally under both the old and new code paths
- The entrypoint script's `pg_isready` wait, migration, and seed steps are
  the exact same commands already proven working locally in Milestones 3 and 9

## To actually run it (exact steps)
```bash
cd coldchain-digital-twin
docker-compose up --build
```
Then:
- Backend: http://localhost:5000/api/health
- Swagger docs: http://localhost:5000/api/docs
- Frontend: http://localhost:3000
- Default login: `admin` / `admin123`

## A real finding: unnecessary image bloat
`ml/models/` is 57MB, but the deployed backend (`ml_service.py`) only loads
4 files: the LSTM (`.keras`, 444KB), the reference classifier, the
IsolationForest, and the feature scaler. The Random Forest baseline joblib
alone is **53MB** and is never loaded at serving time — it exists only for
the Milestone 4 comparison report. A production Dockerfile would exclude
`ml/models/baseline_*.joblib` and the raw/engineered training CSVs in
`data/processed/` (another ~27MB) from the image via `.dockerignore`,
saving ~80MB. Left in for this build since the deliverable prioritizes a
working, traceable pipeline over a minimal image, but flagged rather than
silently shipped.

## What's deployed vs. the "real public URL" option
Per the Definition of Done, actual public deployment (Vercel/Render/Neon)
requires accounts and credentials that are yours, not something this
sandbox can create — the person using this build should decide whether to
pursue that separately. Docker Compose is the accepted fallback "done"
state, and everything above it has been verified as thoroughly as this
environment allows.
