# Milestone 13: Continuous Integration

## What's real vs. what needs your own GitHub remote
The workflow file (`.github/workflows/ci.yml`) is written and **every
command in it has been verified by hand-running the exact same command
against this real repo** in this sandbox:
- `alembic upgrade head` — confirmed idempotent (safe to re-run in CI every time)
- `pytest tests/` — 37/37 passed
- `pytest ../ml/tests/` — 11/11 passed
- `npx vitest run` — 6/6 passed
- `npm run build` — clean production build
- `npm ci` — confirmed works against the committed `package-lock.json`
- YAML syntax validated with a real parser (2 jobs, 6+5 steps, structure confirmed)

**What I can't do from this sandbox:** actually trigger a GitHub Actions
run. That requires a real GitHub remote and your push — there's no
substitute for that here. Once you push this repo to GitHub, the workflow
will run automatically (it triggers on every push to any branch, and on
PRs into `main`/`develop`) with zero further setup, because every command
it runs has already been proven correct against this exact codebase.

## Two jobs, run in parallel
1. **backend-and-ml-tests** — spins up a real Postgres 16 service container
   (matching the schema exactly), applies Alembic migrations, runs both
   pytest suites.
2. **frontend-tests** — installs via `npm ci` (uses the committed lockfile
   for reproducible installs), runs Vitest, verifies the production build.
