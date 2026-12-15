"""
Experiment 7: Why is accuracy 99.5%, and what happens when the model must really PREDICT?

The deployed LSTM estimates the risk at the CURRENT step from a window that already contains the current reading
(nowcasting). The label is a deterministic function of those same readings, so the task is nearly trivially learnable.
A spoilage PREDICTION system should forecast: here the same architecture, features and training recipe predict the
reference label/risk H steps AHEAD (1 step = 10 minutes), using only information available now.

Reference points reported next to each horizon:
  persistence = 'assume the label H steps from now equals the label now' (needs no model)

Nothing is tuned to hit a target accuracy; whatever the numbers are, they are the numbers.
Run:  python ml/src/19_forecast_horizon.py      (about 80 s per trained model)
"""
import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "ml" / "src"))
from mc_dropout import mc_dropout_predict

DATA = BASE / "data" / "processed"
DOCS = BASE / "docs"
STEPS = 49
HORIZONS = tuple(int(a) for a in sys.argv[1:]) or (3, 6, 12)   # optional: python 19_forecast_horizon.py 6 12
SEEDS = (11, 22, 33)


def build_model(shape, rate=0.3):
    i = keras.Input(shape=shape)
    x = keras.layers.LSTM(64, return_sequences=True)(i)
    x = keras.layers.Dropout(rate)(x, training=None)
    x = keras.layers.LSTM(32)(x)
    x = keras.layers.Dropout(rate)(x, training=None)
    x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Dropout(rate)(x, training=None)
    o = keras.layers.Dense(1, activation="sigmoid")(x)
    m = keras.Model(i, o)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return m


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); tot = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < bins - 1 else (p >= lo) & (p <= hi)
        if m.sum():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def shift(arr_X, arr_y, arr_l, h):
    """arr_X: (n*49, 12, F) in shipment order. Window k of a shipment ends at step 11+k; its target is window k+h's target."""
    n = len(arr_X) // STEPS
    X = arr_X.reshape(n, STEPS, *arr_X.shape[1:])[:, : STEPS - h]
    y = arr_y.reshape(n, STEPS)[:, h:]
    l = arr_l.reshape(n, STEPS)[:, h:]
    l_now = arr_l.reshape(n, STEPS)[:, : STEPS - h]
    return (X.reshape(-1, *arr_X.shape[1:]), y.reshape(-1), l.reshape(-1), l_now.reshape(-1))


def main():
    d = np.load(DATA / "lstm_sequences.npz")
    out_path = DOCS / "forecast_horizon_results.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for h in HORIZONS:
        Xtr, ytr, ltr, _ = shift(d["X_train"], d["y_train"], d["ylab_train"], h)
        Xva, yva, _, _ = shift(d["X_val"], d["y_val"], d["ylab_val"], h)
        Xte, yte, lte, lnow = shift(d["X_test"], d["y_test"], d["ylab_test"], h)
        persistence_acc = float(accuracy_score(lte, lnow))
        rows = []
        for s in SEEDS:
            keras.utils.set_random_seed(s)
            m = build_model(Xtr.shape[1:])
            stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
            m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=25, batch_size=128, callbacks=[stop], verbose=0)
            det = m.predict(Xte, verbose=0).ravel()
            tf.random.set_seed(s)
            mu, sd, _ = mc_dropout_predict(m, Xte, 30)
            rows.append({"rmse": float(np.sqrt(mean_squared_error(yte, det))),
                         "accuracy": float(accuracy_score(lte, (det >= 0.5).astype(int))),
                         "roc_auc": float(roc_auc_score(lte, det)),
                         "ece_mc_mean": ece(lte, mu)})
            print(f"h={h} ({h*10} min) seed {s}:", {k: round(v, 4) for k, v in rows[-1].items()}, flush=True)
        out[f"horizon_{h*10}min"] = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows]))} for k in rows[0]}
        out[f"horizon_{h*10}min"]["persistence_accuracy"] = persistence_acc
        print(json.dumps(out[f"horizon_{h*10}min"], indent=1), flush=True)
        (DOCS / "forecast_horizon_results.json").write_text(json.dumps(out, indent=2))
    print("Saved ->", DOCS / "forecast_horizon_results.json")


if __name__ == "__main__":
    main()
