# Milestone 4 & Revision: Model Comparison Report

## Baselines (5-fold CV on train+val, evaluated on held-out chronological test set)
| Model | CV RMSE | Test RMSE | Test Accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|
| linear_regression | 0.2266 | 0.2299 | 0.9036 | 0.7432 | 0.9203 |
| random_forest | 0.0242 | 0.0276 | 0.9928 | 0.9846 | 0.9995 |
| gradient_boosting | 0.0285 | 0.0318 | 0.9921 | 0.9831 | 0.9996 |
| xgboost (current-step row) | 0.0198 | 0.0215 | 0.9947 | 0.9887 | 0.9998 |
| xgboost (same 12-step windows as LSTM) | — | 0.0314 | 0.9922 | — | 0.9996 |

## LSTM (chronological split — NOT k-fold CV, per methodology requirement)
| Model | Test RMSE | Test Accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| **lstm (deployed)** | **0.0265** | **0.9959** | **0.9923** | **0.9996** |

## Label Diagnostics & Fair LSTM vs. XGBoost Comparison (`21`, `22`, `19`, `16`)
- **No overfitting:** LSTM accuracy is `99.62%` (train), `99.73%` (val), and `99.59%` (test), with `95%` bootstrap CI `[99.39%, 99.78%]` over 120 test shipments (`99.53 ± 0.17%` across 5 seeds; `99.47 ± 0.12%` without delay/distance features).
- **No leakage:** Permuted-label control drops to `73.3%` test accuracy (majority-class baseline). High current-step accuracy reflects exact label dependency on the reference classifier (`100%` agreement; raw-only XGBoost hits `99.31%`).
- **Forecasting horizons (`19_forecast_horizon.py`, `22_xgboost_vs_lstm.py`):**

| Setting | LSTM | XGBoost (12-step windows) | Persistence |
|---|---|---|---|
| Current step (`0 min`) | 99.5% | 99.2% | — |
| `10 min` ahead | 96.0% | 95.7% | 95.7% |
| `30 min` ahead | 93.7% | 93.6% | 92.8% |
| `120 min` ahead | 91.1% | 91.5% | 86.6% |
| Noise $\sigma=0.5$ | **82.4%** | 77.5% | — |
| Noise $\sigma=1.0$ | **72.8%** | 67.5% | — |

- **Why LSTM over XGBoost:** While equivalent in clean-horizon accuracy, the LSTM degrades more slowly under input noise (`+5.3` points at $\sigma=1.0$) and natively supports calibrated MC Dropout uncertainty (`98.7%` 95%-interval coverage).
