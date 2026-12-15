"""
Experiment 9: label dependency, leakage and overfitting checks (reviewer 1, comments 2-3).
 (a) is the label an exact function of the current raw readings? (reference classifier applied to test.csv)
 (b) can a NON-sequential model with only the current raw readings reach the same accuracy?
 (c) train / validation / test accuracy of the deployed LSTM, plus a bootstrap CI over the 120 test shipments
 (d) shuffled-label control: an LSTM trained on randomly permuted labels
Run:  python ml/src/21_label_diagnostics.py
"""
import os, json, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
from pathlib import Path
from tensorflow import keras
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier
BASE = Path(__file__).resolve().parents[3]; D = BASE / "data" / "processed"
d = np.load(D / "lstm_sequences.npz"); out = {}
train, test = pd.read_csv(D / "train.csv"), pd.read_csv(D / "test.csv")
cols = ["temperature_c", "humidity_pct", "light_lux", "co2_ppm", "fruit_type"]
ref = joblib.load(BASE / "ml" / "models" / "reference_classifier.joblib")
p = ref.predict_proba(test[cols])[:, 1]
out["a_label_equals_reference_on_current_readings"] = {"label_agreement": float(accuracy_score(test.spoilage_label, (p >= .5).astype(int))), "max_abs_risk_diff": float(np.abs(p - test.spoilage_risk_reference).max())}
oh = lambda df: pd.get_dummies(df[cols], columns=["fruit_type"]).astype(float)
Xtr, Xte = oh(train), oh(test)[oh(train).columns]
xg = XGBClassifier(n_estimators=200, max_depth=4, verbosity=0).fit(Xtr, train.spoilage_label)
q = xg.predict_proba(Xte)[:, 1]
out["b_current_readings_only_xgboost"] = {"accuracy": float(accuracy_score(test.spoilage_label, q > .5)), "auc": float(roc_auc_score(test.spoilage_label, q))}
m = keras.models.load_model(BASE / "ml" / "models" / "lstm_spoilage_model.keras")
acc = lambda X, l: float(accuracy_score(l, (m.predict(X, verbose=0).ravel() >= .5).astype(int)))
out["c_lstm_accuracy"] = {"train": acc(d["X_train"], d["ylab_train"]), "val": acc(d["X_val"], d["ylab_val"]), "test": acc(d["X_test"], d["ylab_test"])}
pred = (m.predict(d["X_test"], verbose=0).ravel() >= .5).astype(int).reshape(-1, 49); lab = d["ylab_test"].reshape(-1, 49)
corr = (pred == lab).mean(1); rng = np.random.default_rng(0)
bs = [corr[rng.integers(0, len(corr), len(corr))].mean() for _ in range(2000)]
out["c_lstm_test_accuracy_bootstrap_95ci_over_shipments"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
keras.utils.set_random_seed(7)
perm = np.random.default_rng(7).permutation(len(d["y_train"]))
def build(shape, r=0.3):
    i = keras.Input(shape=shape); x = keras.layers.LSTM(64, return_sequences=True)(i); x = keras.layers.Dropout(r)(x, training=None)
    x = keras.layers.LSTM(32)(x); x = keras.layers.Dropout(r)(x, training=None); x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Dropout(r)(x, training=None); o = keras.layers.Dense(1, activation="sigmoid")(x)
    k = keras.Model(i, o); k.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse"); return k
sh = build(d["X_train"].shape[1:])
sh.fit(d["X_train"], d["y_train"][perm], validation_data=(d["X_val"], d["y_val"][np.random.default_rng(8).permutation(len(d["y_val"]))]), epochs=25, batch_size=128, verbose=0,
       callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
ps = sh.predict(d["X_test"], verbose=0).ravel()
out["d_shuffled_label_control"] = {"test_accuracy": float(accuracy_score(d["ylab_test"], (ps >= .5).astype(int))), "share_spoiled_in_test": float(d["ylab_test"].mean())}
print(json.dumps(out, indent=2)); (BASE / "docs" / "label_diagnostics_results.json").write_text(json.dumps(out, indent=2))
