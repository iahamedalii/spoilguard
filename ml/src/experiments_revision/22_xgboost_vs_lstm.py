"""
Experiment 10: fair XGBoost vs LSTM comparison (reviewer 2).
XGBoost gets EXACTLY the LSTM's input (the 12-step window of 16 standardised features, flattened to 192 values) and
the same chronological shipment split. Compared: current step, forecasting 10/30/120 minutes ahead, and input noise.
The LSTM figures come from 16_seeds_leakage_ensemble.py / 19_forecast_horizon.py / the noise test below.
Run:  python ml/src/22_xgboost_vs_lstm.py
"""
import os, sys, json, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"; warnings.filterwarnings("ignore")
import numpy as np
from pathlib import Path
from xgboost import XGBRegressor
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error
BASE = Path(__file__).resolve().parents[3]
d = np.load(BASE / "data" / "processed" / "lstm_sequences.npz"); STEPS = 49
def shift(X, y, l, h):
    n = len(X) // STEPS; Xs = X.reshape(n, STEPS, *X.shape[1:])[:, :STEPS - h]
    return Xs.reshape(-1, *X.shape[1:]), y.reshape(n, STEPS)[:, h:].reshape(-1), l.reshape(n, STEPS)[:, h:].reshape(-1)
flat = lambda A: A.reshape(len(A), -1)
out = {}; rng = np.random.default_rng(3)
for h in (0, 1, 3, 12):
    Xtr, ytr, _ = shift(d["X_train"], d["y_train"], d["ylab_train"], h)
    Xte, yte, lte = shift(d["X_test"], d["y_test"], d["ylab_test"], h)
    m = XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.1, tree_method="hist", n_jobs=2, random_state=0).fit(flat(Xtr), ytr)
    p = np.clip(m.predict(flat(Xte)), 0, 1)
    out[f"horizon_{h*10}min"] = {"accuracy": float(accuracy_score(lte, p >= .5)), "auc": float(roc_auc_score(lte, p)), "rmse": float(np.sqrt(mean_squared_error(yte, p)))}
    print("horizon", h * 10, out[f"horizon_{h*10}min"], flush=True)
    if h == 0:
        for s in (0.25, 0.5, 1.0):
            accs = []
            for r in range(3):
                Xn = d["X_test"].copy(); Xn[:, :, :12] += rng.normal(0, s, Xn[:, :, :12].shape).astype(np.float32)
                accs.append(accuracy_score(d["ylab_test"], np.clip(m.predict(flat(Xn)), 0, 1) >= .5))
            out[f"noise_sigma_{s}"] = {"accuracy": float(np.mean(accs))}; print("noise", s, out[f"noise_sigma_{s}"], flush=True)
print(json.dumps(out, indent=2)); (BASE / "docs" / "xgboost_vs_lstm_results.json").write_text(json.dumps(out, indent=2))
