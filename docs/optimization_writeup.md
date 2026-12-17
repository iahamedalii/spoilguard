# Milestone 14 & Revision: Optimization

## 1. Database Indexing
Added indexes on every foreign key (`shipment_id` across `sensor_readings`, `predictions`, `routes`, `alerts`, `shipment_events`) and every timestamp column used for `ORDER BY`, applied via Alembic migration:
```text
alerts.shipment_id, alerts.timestamp
predictions.shipment_id, predictions.prediction_timestamp
routes.shipment_id, routes.created_at
sensor_readings.shipment_id, sensor_readings.timestamp
shipment_events.shipment_id, shipment_events.timestamp
```

## 2. Structured Logging
JSON-formatted request logs via a Flask `after_request` hook logging method, path, status, duration (`ms`), and remote address.

## 3. Pagination
Added to `/api/shipments` and `/api/alerts` (`?page=&per_page=`, max `100`/page), returning `{items, page, per_page, total, total_pages}`. `Overview.jsx` requests `per_page: 100` for both endpoints and renders the true database `total` count in the Total Shipments card.

## 4. OpenAPI / Swagger Docs
`openapi.yaml` (OpenAPI 3.0) served as JSON at `/api/openapi.json` and interactive Swagger UI at `/api/docs`.

## 5. Batched MC Dropout Inference Optimization (`mc_dropout_predict_fast`)
Running 30 MC Dropout forward passes sequentially in a loop originally caused `/api/predict` to take **`1,855 ms` median** (`0.52 req/s` under concurrent load).

- **Optimization (`ml/src/mc_dropout.py`, `backend/app/services/ml_service.py`):** Tiles the single request window `30×` (`(30, 12, 16)`) into **one batched `@tf.function` forward call**, warmed up once during `_lazy_load()` at server startup. Each copy receives an independent dropout mask (`0.0041` mean absolute risk diff vs. sequential).
- **Measured speedup (`14_batched_mc_latency.py`, `24_api_performance.py`):**
  - Model inference only: `2,365.5 ms` → `86.8 ms` eager / **`2.97 ms`** compiled.
  - **Live `/api/predict` (full HTTP + DB + hysteresis):** `1,855 ms` → **`24.76 ms` median** (`28.48 ms` p95, `41.27 ms` p99) — **~75× faster**.
  - **Concurrent throughput (5 threads × 4 requests):** `0.52 req/s` → **`35.15 req/s`** (~68× higher).
  - `/api/routing/path`: `4.97 ms` median; raw PostgreSQL query: `0.20 ms` median.
