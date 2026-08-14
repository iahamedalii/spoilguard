FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc curl postgresql-client && \
    rm -rf /var/lib/apt/lists/*

# Build context is the REPO ROOT (see docker-compose.yml), because
# app/services/ml_service.py resolves ml/, data/, and docs/ as siblings
# of backend/ at the repo root (BASE = parents[3] from ml_service.py).
WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend/ backend/
COPY ml/ ml/
COPY data/ data/
COPY docs/ docs/

WORKDIR /app/backend
RUN chmod +x entrypoint.sh

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:5000/api/health || exit 1

ENTRYPOINT ["./entrypoint.sh"]
