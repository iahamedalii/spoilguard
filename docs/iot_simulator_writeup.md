# Milestone 10: IoT Simulator

## Design
`scripts/iot_simulator.py` runs 6 shipments **concurrently in separate threads**, each making real HTTP requests against the live Flask API (`/api/sensor-data`, `/api/predict`) — not mocked. 10-minute simulated intervals are compressed to `REAL_INTERVAL_SEC = 5` seconds (`40` timesteps, ~3m 20s per full run) so live updates can be watched clearly on the dashboard. Scenario mix: 3 stable, 2 degrading (scripted cooling-failure onset), 1 sensor-fault (scripted stuck-value or impossible-spike run).

Run from `backend/`:
```bash
python ../scripts/iot_simulator.py
```

## Real results from a live concurrent run
| Shipment | Scenario | Outcome |
|---|---|---|
| 16, 17, 18 | stable | NORMAL throughout, risk ≈ 0.0 |
| 19 | degrading | NORMAL → MONITOR as risk climbed to 0.82 |
| 20 | degrading | NORMAL → WARN as risk climbed to 0.99 (uncertainty not low enough for auto-REROUTE — correctly conservative) |
| 21 | fault (spike) | **All 4 injected fault readings correctly flagged** (`is_sensor_fault: True`), `FLAG_SENSOR_FAULT` action fired each time, `spoilage_risk: None` (prediction correctly skipped) |

## Honest edge case found during testing
The reading **immediately after** a sustained spike fault ended was also flagged as a fault (step 16, temp correctly back to 23.1°C but still `fault_flag=True`). Cause: 4 consecutive flat readings at the spike value (90.0°C) drove the local rolling volatility to ~0, so the jump back to a normal value registered as a large z-score relative to that artificially low volatility — a real limitation of the local-volatility approach from Milestone 6, documented rather than hidden.

## Also confirmed
A `fault_len` of 2 identical stuck readings was **not** detected, matching Milestone 6's 3-reading stuck-detection threshold.
