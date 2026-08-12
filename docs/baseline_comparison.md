# Baseline Model Comparison (Milestone 4)

5-fold CV on train+val (chronological train/val sets combined, row-level CV since features are self-contained), final evaluation on the held-out chronological test set (120 shipments never seen during training).

| Model | CV RMSE | Test RMSE | Test ROC-AUC |
|---|---|---|---|
| linear_regression | 0.2266 ± 0.0028 | 0.2299 | 0.9203 |
| random_forest | 0.0242 ± 0.0013 | 0.0276 | 0.9995 |
| gradient_boosting | 0.0285 ± 0.0013 | 0.0318 | 0.9996 |
| xgboost | 0.0198 ± 0.0010 | 0.0215 | 0.9998 |