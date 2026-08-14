# Milestone 14: Optimization

## 1. Database Indexing
Added indexes on every foreign key (`shipment_id` across sensor_readings,
predictions, routes, alerts, shipment_events) and every timestamp column
used for `ORDER BY` (the app's most common query pattern). Applied via a
real Alembic migration, verified live in Postgres:
```
alerts.shipment_id, alerts.timestamp
predictions.shipment_id, predictions.prediction_timestamp
routes.shipment_id, routes.created_at
sensor_readings.shipment_id, sensor_readings.timestamp
shipment_events.shipment_id, shipment_events.timestamp
```

## 2. Structured Logging
JSON-formatted request logs via a Flask `after_request` hook — every
request logs method, path, status, duration, and remote address. Verified
live output:
```json
{"timestamp": "2026-08-14T01:42:10", "level": "INFO", "message": "request", "method": "GET", "path": "/api/health", "status": 200, "duration_ms": 0.24, "remote_addr": "127.0.0.1"}
```

## 3. Pagination
Added to `/api/shipments` and `/api/alerts` (`?page=&per_page=`, max 100/page).
**This changed the response shape** (bare list → `{items, page, per_page,
total, total_pages}`) — updated the pytest suite and the frontend pages
that consume these endpoints, then re-verified both (32/32 backend tests,
6/6 frontend tests, clean production build) so nothing silently broke.
Verified live: page 1 and page 2 of 21 real shipments returned correctly
distinct, non-overlapping results with accurate totals.

## 4. OpenAPI / Swagger docs
Real `openapi.yaml` (OpenAPI 3.0) covering all 12 documented endpoints,
served as JSON at `/api/openapi.json` and browsable via Swagger UI at
`/api/docs` — both verified live (200 OK, 12 real paths).

## A real bug caught during this milestone
Adding the OpenAPI route introduced a `import yaml` with no `pyyaml` in
`requirements` — the full pytest suite immediately caught it (13 setup
errors) before it reached anywhere else. Fixed by installing `pyyaml` and
re-verifying the full suite passed again.
