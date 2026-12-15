"""
Experiment 4: (a) variance across random seeds, (b) a leakage ablation, (c) MC Dropout vs a deep ensemble.

(a) trains the paper's LSTM with several seeds (same architecture, optimiser and early stopping as 07_train_lstm.py)
(b) repeats the training WITHOUT `delivery_delay_hours` and `distance_remaining_km`. In 04_feature_engineering.py
    the delay only grows after a degrading trajectory starts to fail, so it can leak the scenario into the inputs;
    distance_remaining_km is synthetic logistics context, not a sensor reading.
(c) uses the seed models as a deep ensemble (dropout OFF at inference) and compares its calibration and
    uncertainty quality with single-model MC Dropout (30 passes) on the same test set.

Takes roughly 2 minutes per trained model on a laptop CPU.  Run:  python ml/src/16_seeds_leakage_ensemble.py
"""
import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import joblib
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "ml" / "src"))
from mc_dropout import mc_dropout_predict

DATA = BASE / "data" / "processed"
MODELS = BASE / "ml" / "models"
DOCS = BASE / "docs"
SEEDS = [11, 22, 33, 44, 55]
EPS = 1e-6


def build_model(input_shape, dropout_rate=0.3):          # identical to 07_train_lstm.py
    inputs = keras.Input(shape=input_shape)
    x = keras.layers.LSTM(64, return_sequences=True)(inputs)
    x = keras.layers.Dropout(dropout_rate)(x, training=None)
    x = keras.layers.LSTM(32)(x)
    x = keras.layers.Dropout(dropout_rate)(x, training=None)
    x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Dropout(dropout_rate)(x, training=None)
    outputs = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < bins - 1 else (p >= lo) & (p <= hi)
        if m.sum():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def nll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def train_one(Xtr, ytr, Xva, yva, seed):
    keras.utils.set_random_seed(seed)
    model = build_model(Xtr.shape[1:])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=25, batch_size=128, callbacks=[stop], verbose=0)
    return model, len(hist.history["loss"])


def evaluate(model, X, y, ylab, seed):
    det = model.predict(X, verbose=0).ravel()
    tf.random.set_seed(seed)
    mu, sd, _ = mc_dropout_predict(model, X, 30)
    return {
        "test_rmse": float(np.sqrt(mean_squared_error(y, det))),
        "test_accuracy": float(accuracy_score(ylab, (det >= 0.5).astype(int))),
        "test_roc_auc": float(roc_auc_score(ylab, det)),
        "ece_mc_mean": ece(ylab, mu),
    }


def summarise(rows):
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows]))} for k in rows[0]}


def main():
    d = np.load(DATA / "lstm_sequences.npz")
    Xtr, ytr = d["X_train"], d["y_train"]
    Xva, yva = d["X_val"], d["y_val"]
    Xte, yte, ylab = d["X_test"], d["y_test"], d["ylab_test"]
    cols = joblib.load(MODELS / "lstm_feature_columns.joblib")
    keep = [i for i, c in enumerate(cols) if c not in ("delivery_delay_hours", "distance_remaining_km")]
    print("Dropped features in ablation:", [c for c in cols if c not in [cols[i] for i in keep]])

    results = {}
    full_models = []
    rows, epochs = [], []
    for s in SEEDS:
        m, ep = train_one(Xtr, ytr, Xva, yva, s)
        full_models.append(m); epochs.append(ep)
        rows.append(evaluate(m, Xte, yte, ylab, s))
        print(f"[full features] seed {s}: epochs={ep} ", {k: round(v, 4) for k, v in rows[-1].items()})
    results["full_features_over_seeds"] = summarise(rows)
    results["full_features_epochs"] = epochs

    rows2, epochs2 = [], []
    for s in SEEDS:
        m, ep = train_one(Xtr[:, :, keep], ytr, Xva[:, :, keep], yva, s)
        epochs2.append(ep)
        rows2.append(evaluate(m, Xte[:, :, keep], yte, ylab, s))
        print(f"[without delay/distance] seed {s}: epochs={ep} ", {k: round(v, 4) for k, v in rows2[-1].items()})
    results["without_delay_and_distance_over_seeds"] = summarise(rows2)
    results["without_delay_and_distance_epochs"] = epochs2

    # (c) ensemble vs MC dropout (seed-0 model, 30 passes)
    preds = np.stack([m.predict(Xte, verbose=0).ravel() for m in full_models])
    ens_mu, ens_sd = preds.mean(0), preds.std(0)
    tf.random.set_seed(1)
    mc_mu, mc_sd, _ = mc_dropout_predict(full_models[0], Xte, 30)
    for name, mu, sd in (("mc_dropout_single_model_30_passes", mc_mu, mc_sd), ("deep_ensemble_5_models", ens_mu, ens_sd)):
        err = np.abs(mu - yte)
        results[name] = {
            "ece": ece(ylab, mu),
            "brier": float(np.mean((mu - ylab) ** 2)),
            "nll": nll(ylab, mu),
            "accuracy": float(accuracy_score(ylab, (mu >= 0.5).astype(int))),
            "spearman_uncertainty_vs_abs_error": float(spearmanr(sd, err)[0]),
            "interval_95_coverage_of_reference_risk": float(np.mean(np.abs(mu - yte) <= 1.96 * sd)),
            "mean_uncertainty": float(sd.mean()),
        }

    print(json.dumps(results, indent=2))
    (DOCS / "seeds_leakage_ensemble_results.json").write_text(json.dumps(results, indent=2))
    print("Saved ->", DOCS / "seeds_leakage_ensemble_results.json")


if __name__ == "__main__":
    main()
