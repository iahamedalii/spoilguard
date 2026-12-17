# Milestone 7 & Revision: Decision Engine & Hysteresis

## Matrix
| Risk \ Uncertainty | LOW ($\le 0.0014$) | MEDIUM | HIGH ($\ge 0.0254$) |
|---|---|---|---|
| **HIGH ($\ge 0.60$)** | REROUTE | WARN | MONITOR |
| **MEDIUM ($0.40–0.60$)** | WARN | MONITOR | MONITOR |
| **LOW ($< 0.40$)** | NORMAL | NORMAL | NORMAL |

Sensor fault (from Milestone 6's detector) overrides everything -> `FLAG_SENSOR_FAULT`.

## Thresholds (data-derived from Milestone 5)
- Risk boundaries (`0.40 / 0.60`) match the calibration transition band.
- Uncertainty boundaries (`0.0014 / 0.0254`) reuse validation-set 33rd/67th percentiles.

## Live Asymmetric Hysteresis (`M=2, K=2`)
Implemented in `backend/app/services/decision_engine.py` (`hysteresis_state`, `decide_with_hysteresis`) and wired into `/api/predict` (`backend/app/routes/predictions.py`):
- **Entry (`M=2`):** Requires 2 consecutive non-faulty readings with `risk >= 0.60` and `uncertainty <= 0.0014` before triggering `REROUTE` (first reading holds as `WARN`).
- **Exit (`K=2`):** Once in `REROUTE`, ignores noisy uncertainty fluctuations and exits only after 2 consecutive readings with `risk < 0.60`.
- **Sensor faults:** Maintain the current hysteresis state while returning `FLAG_SENSOR_FAULT`.

## Policy Comparison (`13_policy_comparison.py`, 120 test shipments, 5 MC runs)
| Policy | Reroute Readings | Route Calls | Flips/Shipment | Recall | Delay (min) |
|---|---|---|---|---|---|
| Risk only | 1,430 | 128 | 1.73 | 0.92 | 11 |
| Risk + uncertainty | 595 | 214 | 3.40 | 0.38 | 85 |
| Risk + hysteresis | 1,421 | 75 | 0.94 | 0.87 | 31 |
| **Risk + unc. + hysteresis** | **804** | **30** | **0.25** | **0.51** | **117** |

- **Alert coverage:** Although automatic reroute recall is `0.51`, **`100%` of spoiled shipments still receive at least a `MONITOR` alert** (`0` delay) and `52.7%` receive `WARN` or `REROUTE`.
- **Real-data validation (`20_real_data_validation.py`, `8,115` real rows):** `NORMAL` rows are Bad in `0.24%` of cases vs. `98.4%` (`MONITOR`), `99.8%` (`WARN`), and `100.0%` (`REROUTE`).
