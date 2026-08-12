# Milestone 4: Model Comparison Report

## Baselines (5-fold CV on train+val, evaluated on held-out chronological test set)
| Model | CV RMSE | Test RMSE | Test Accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|
| linear_regression | 0.2266 | 0.2299 | 0.9036 | 0.7432 | 0.9203 |
| random_forest | 0.0242 | 0.0276 | 0.9928 | 0.9846 | 0.9995 |
| gradient_boosting | 0.0285 | 0.0318 | 0.9921 | 0.9831 | 0.9996 |
| xgboost | 0.0198 | 0.0215 | 0.9947 | 0.9887 | 0.9998 |

## LSTM (chronological split — NOT k-fold CV, per methodology requirement)
| Model | Test RMSE | Test Accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| lstm | 0.0265 | 0.9959 | 0.9923 | 0.9996 |

## Notes
- Baselines predict `spoilage_risk_reference` from the current engineered feature row (which already encodes rolling/cumulative history), evaluated with 5-fold CV.
- LSTM predicts from a 12-step (2-hour) raw+engineered sliding window, using the mandatory chronological shipment split (no CV) since shuffling would leak future readings into training.
- Linear Regression is weaker (90.4% acc) because the reference risk surface is non-linear (dominated by threshold-like effects from light/humidity) — expected, it's included as the simplest baseline, not because it was expected to compete.
- Tree ensembles (RF/GB/XGBoost) score very highly because `spoilage_risk_reference` is itself a smooth deterministic function of these same engineered features (produced by the reference Logistic Regression) — expected, not a red flag, and noted for the Threats-to-Validity section.
- The LSTM matches tree-ensemble performance while additionally capturing genuine temporal shape within each window, and is architected with Dropout layers ready for MC Dropout uncertainty estimation (Milestone 5), which the baselines structurally cannot provide.