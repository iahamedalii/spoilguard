#!/bin/sh
set -e

echo "Waiting for Postgres..."
until pg_isready -h "${POSTGRES_HOST:-postgres}" -p "${POSTGRES_PORT:-5432}" -U "${POSTGRES_USER:-coldchain_app}" 2>/dev/null; do
  sleep 1
done
echo "Postgres is ready."

echo "Applying database migrations..."
alembic upgrade head

echo "Seeding database (idempotent -- safe to run every startup)..."
python3 seed.py

echo "Starting server..."
exec gunicorn --worker-class eventlet -w 1 --bind 0.0.0.0:5000 --timeout 120 run:app
