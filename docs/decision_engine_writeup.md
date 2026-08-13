# Milestone 7: Decision Engine

## Matrix
| Risk \ Uncertainty | LOW | MEDIUM | HIGH |
|---|---|---|---|
| **HIGH** | REROUTE | WARN | MONITOR |
| **MEDIUM** | WARN | MONITOR | MONITOR |
| **LOW** | NORMAL | NORMAL | NORMAL |

Sensor fault (from Milestone 6's detector) overrides everything -> `FLAG_SENSOR_FAULT`.

## Thresholds (not arbitrary — reused from earlier milestones)
- Risk LOW/MEDIUM/HIGH boundaries (0.40 / 0.60) match the calibration
  transition band found in Milestone 5's reliability diagram.
- Uncertainty LOW/MEDIUM/HIGH boundaries reuse Milestone 5's data-derived
  validation-set percentile thresholds directly.

## Validation against real model outputs (test set, 5,880 predictions)
| Action | Count | % |
|---|---|---|
| NORMAL | 4,164 | 70.8% |
| MONITOR | 702 | 11.9% |
| REROUTE | 593 | 10.1% |
| WARN | 370 | 6.3% |
| FLAG_SENSOR_FAULT | 51 | 0.9% |

Spot checks passed: sensor-fault rows always route to FLAG_SENSOR_FAULT
regardless of the computed risk score; the 5 highest-risk real predictions
(risk=1.0, uncertainty≈0) all correctly triggered REROUTE; the 5 lowest-risk
predictions correctly returned NORMAL (except one that was a genuine
injected sensor fault, correctly overridden).
