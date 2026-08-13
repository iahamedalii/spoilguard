# Milestone 6: Sensor Anomaly Detection

## Design
Two layers, run in sequence before every prediction:
1. **Rule-based**: physically implausible values (temp outside [-25, 60]°C,
   humidity outside [0,100]%, negative light/CO2) and "stuck sensor"
   detection (≥3 consecutive identical readings).
2. **Isolation Forest**: trained on a jump z-score feature (see below),
   catching subtler anomalies the rules miss.

## A real false-positive investigation (not glossed over)
The first version used raw `temp_change_rate` / `humidity_change_rate` as
Isolation Forest features. Result: **17% precision** despite 91% recall —
309 false positives on the test set. Diagnosis: **83% of the false
positives (256/309) were genuine degrading shipments**, not sensor faults.
Raw rate-of-change can't distinguish "real cooling-failure drift" (fast but
smooth) from "sensor glitch" (abrupt, discontinuous) — both look like large
changes to a model that only sees magnitude.

**Fix:** added `temp_jump_zscore` — each step's change relative to the
*recent local volatility* (rolling std of the last 5 readings), not its raw
size. Genuine drift is smooth relative to its own local volatility (which is
itself elevated during drift); a sensor glitch is abrupt relative to
whatever the local volatility was, because it's a discontinuity, not a
continuation of the trend.

**Result after the fix:**

| Metric | Before (raw rate) | After (jump z-score) |
|---|---|---|
| Precision | 0.169 | **0.512** |
| Recall | 0.913 | 0.913 |
| F1 | 0.286 | **0.656** |
| False positives (test set) | 309 | 60 |

Evaluated against the **real injected fault labels** from Milestone 2's
simulator (69 real fault rows in the 7,200-row test set) — not eyeballed.

## Honest limitation
Of the 63 real faults caught, **all 63 were caught by the rule layer alone**
(0 false positives from rules); the Isolation Forest layer added **0**
additional true positives on top, though it does add the residual 60 false
positives. This is because both injected fault types (stuck value,
impossible spike) are cleanly caught by simple physical/stuck-value rules
on this dataset — the ML layer isn't earning its keep here. It would likely
add real value against subtler fault modes not simulated in Milestone 2
(e.g. slow sensor drift/miscalibration rather than hard failure) — flagged
as a Threats-to-Validity item and a natural extension.

6 real faults (8.7%) were missed by both layers — brief stuck-value runs
shorter than the 3-step detection window, a deliberate precision/recall
tradeoff (a shorter window would catch these but flag more normal noise
as "stuck").

See `anomaly_detection_results.json` for full numeric results.
