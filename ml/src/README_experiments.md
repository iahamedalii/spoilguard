# Experiment scripts (13 to 19)

Put the `.py` files in your project's `ml/src/` folder, next to `mc_dropout.py`. They use the same
folder layout as your other scripts (`data/processed/`, `ml/models/`, `docs/`) and need no new
data. They read the existing `lstm_spoilage_model.keras`, `lstm_sequences.npz`, `test.csv` and
`fruit_spoilage_clean.csv`. Extra packages: only `scipy` (already installed with scikit-learn).

Run from the project root, for example `python ml/src/13_policy_comparison.py`.

| Script | What it answers | Time (laptop CPU) |
|---|---|---|
| 13_policy_comparison.py | Does hysteresis fix oscillation? Four rerouting policies, recall, delay, alert coverage, threshold sensitivity | about 2 min |
| 14_batched_mc_latency.py | How much faster is one batched MC Dropout call than 30 sequential calls? (**use these numbers in the paper**) | about 2 min |
| 15_calibration_methods.py | Temperature scaling, isotonic regression, Brier, NLL, interval coverage, does kappa predict error? | about 1 min |
| 16_seeds_leakage_ensemble.py | 5-seed variance, ablation without delay/distance features, MC Dropout vs deep ensemble | about 15 min |
| 17_independent_label_check.py | Do the reference labels agree with a temperature-based quality-loss index? | about 1 min |
| 18_noise_robustness.py | Does uncertainty gating protect against noisy inputs? (needs 13_policy_comparison.py in the same folder) | about 4 min |
| 19_forecast_horizon.py | Accuracy when the model must predict 30, 60 and 120 minutes ahead. Optional arguments: horizons in steps, e.g. `python ml/src/19_forecast_horizon.py 6` | about 5 min per horizon |
| experiments_revision/20_real_data_validation.py | Real-data validation on `fruit_spoilage_clean.csv` (8,115 rows), cross-fruit transfer, and decision consistency | about 1 min |
| experiments_revision/21_label_diagnostics.py | Label dependency, train/val/test overfitting check, 95% bootstrap CI, and shuffled-label control | about 2 min |
| experiments_revision/22_xgboost_vs_lstm.py | Fair XGBoost vs. LSTM comparison on identical 12-step windows across horizons and input noise | about 2 min |
| experiments_revision/23_mc_dropout_checks.py | Pass-count decision agreement, per-fruit uncertainty/ECE, fault-window check, and threshold sensitivity | about 2 min |
| 24_api_performance.py | Live Flask + PostgreSQL `/api/predict`, `/api/routing/path`, DB latency, and concurrent throughput benchmark | under 1 min |

Each script prints its results and saves a JSON file into `docs/`. The JSON files in `results_from_my_run/`
were produced from your uploaded model and data in a separate environment, so your own run may differ in the
last digits. Seed, ensemble, forecast and latency numbers depend on the machine, so **put the numbers from your
own run in the paper**. The hysteresis settings (enter after 2 readings, leave after 2) were fixed before running.
Nothing in these scripts is tuned to reach a target accuracy.
