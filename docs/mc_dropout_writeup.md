# Milestone 5 & Revision: MC Dropout, Calibration & Pass-Count Ablation

## What MC Dropout gives us
Dropout layers (`0.3`), normally disabled at inference, are forced active (`training=True`) for `N` stochastic forward passes on the same input. The **mean** across passes is the risk estimate ($\rho$); the **standard deviation** across passes is the uncertainty estimate ($\kappa$).

## Pass-count ablation (`N = 10 / 30 / 50 / 100`)

| N | Uncertainty-estimate instability | Decision agreement vs. 100-pass ref (`23_mc_dropout_checks.py`) | Latency (ms/sample) |
|---|---|---|---|
| 10 | 0.00712 | 89.0% (88.1%*) | 3.15 |
| **30 (selected)** | **0.00509** | **89.9% (89.6%*)** | **8.25** |
| 50 | 0.00455 | 90.4% (90.3%*) | 14.07 |
| 100 | 0.00413 | 91.7% (91.2%*) | 28.38 |

*\*Paper ablation run; values in `mc_dropout_checks_results.json` shown first.* `N=30` captures most of the stability gain and ~90% action agreement at `<1/3` the cost of `N=100`.

## Calibration & Interval Coverage (`15_calibration_methods.py`, `16_seeds_leakage_ensemble.py`)
- **Raw Expected Calibration Error (ECE):** `0.0594` (step-function reliability diagram; `0.004` after validation-fitted Temperature Scaling with $T=0.036$, `0.002` with isotonic regression).
- **Uncertainty quality:** Spearman rank correlation between $\kappa$ and absolute error is **`0.88`** (`0.931` AUROC for detecting error `> 0.1`).
- **95% interval coverage ($\rho \pm 1.96\kappa$):** Covers the reference risk in **`98.7%`** of test windows (compared to only **`36.0%`** for a 5-model deep ensemble).

## Confidence-level thresholds & cross-condition behavior (`23_mc_dropout_checks.py`)
Validation-set 33rd/67th percentiles:
- `uncertainty <= 0.0014` → **HIGH** confidence (`LOW` $\kappa$)
- `0.0014 < uncertainty < 0.0254` → **MEDIUM** confidence
- `uncertainty >= 0.0254` → **LOW** confidence (`HIGH` $\kappa$)

**Additional checks:**
- **Per-fruit variation:** ECE spans `0.015` (Tomato), `0.039` (Banana), `0.072` (Pineapple), and `0.125` (Orange); real-data cross-validation fold thresholds spanned `0.0005–0.0016` (lower) and `0.0069–0.0126` (upper). Global thresholds should therefore be re-derived per produce/domain.
- **Fault blindness:** `43.1%` of sensor-fault windows still yielded `LOW` $\kappa$, confirming that dedicated fault screening (`09_anomaly_detection.py`) must run before inference.
- **Production speed:** Batched execution via `mc_dropout_predict_fast` reduces 30-pass model latency from `2,365.5 ms` to `86.8 ms` eager (`2.97 ms` compiled).
