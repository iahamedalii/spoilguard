"""
Experiment 8: validation on the REAL labelled data (fruit_spoilage_clean.csv, 8,115 rows, Good/Bad lab labels).
The file is a table of snapshots (no timestamps): it can validate the label source, calibration and the risk/uncertainty
decision logic against real labels, but not the LSTM or the routing.
Run:  python ml/src/20_real_data_validation.py
"""
import os, json, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, tensorflow as tf
from pathlib import Path
from tensorflow import keras
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parents[3]
df = pd.read_csv(BASE / "data" / "processed" / "fruit_spoilage_clean.csv")
NUM = ["temperature_c", "humidity_pct", "light_lux", "co2_ppm"]
X = pd.get_dummies(df[NUM + ["fruit_type"]], columns=["fruit_type"]).astype(float).values
y = df["spoilage_label"].values; fruit = df["fruit_type"].values
out = {"n_rows": int(len(df)), "share_bad": float(y.mean())}

def ece(y, p, bins=10):
    e = np.linspace(0, 1, bins + 1); t = 0.0
    for i in range(bins):
        m = (p >= e[i]) & (p < e[i + 1]) if i < bins - 1 else (p >= e[i]) & (p <= e[i + 1])
        if m.sum(): t += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(t)

skf = StratifiedKFold(5, shuffle=True, random_state=0)
ref = {"logreg": np.zeros(len(y)), "xgboost": np.zeros(len(y))}
for tr, te in skf.split(X, y):
    sc = StandardScaler().fit(X[tr][:, :4]); f = lambda A: np.hstack([sc.transform(A[:, :4]), A[:, 4:]])
    ref["logreg"][te] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(f(X[tr]), y[tr]).predict_proba(f(X[te]))[:, 1]
    ref["xgboost"][te] = XGBClassifier(n_estimators=200, max_depth=4, verbosity=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
out["reference_5fold"] = {k: {"accuracy": float(accuracy_score(y, v > .5)), "auc": float(roc_auc_score(y, v))} for k, v in ref.items()}
lofo = {}
for fr in np.unique(fruit):
    tr = fruit != fr; sc = StandardScaler().fit(X[tr][:, :4])
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr][:, :4]), y[tr])
    lofo[fr] = float(accuracy_score(y[~tr], lr.predict_proba(sc.transform(X[~tr][:, :4]))[:, 1] > .5))
out["leave_one_fruit_out_logreg_accuracy"] = lofo

def mlp():
    i = keras.Input(shape=(X.shape[1],)); h = keras.layers.Dense(64, activation="relu")(i)
    h = keras.layers.Dropout(0.3)(h, training=None); h = keras.layers.Dense(32, activation="relu")(h)
    h = keras.layers.Dropout(0.3)(h, training=None); o = keras.layers.Dense(1, activation="sigmoid")(h)
    m = keras.Model(i, o); m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy"); return m
mu = np.zeros(len(y)); sd = np.zeros(len(y)); lo_hi = []; act = np.empty(len(y), dtype=object)
M = {("HIGH","LOW"):"REROUTE",("HIGH","MEDIUM"):"WARN",("HIGH","HIGH"):"MONITOR",("MEDIUM","LOW"):"WARN",("MEDIUM","MEDIUM"):"MONITOR",("MEDIUM","HIGH"):"MONITOR"}
for k, (tr, te) in enumerate(skf.split(X, y)):
    keras.utils.set_random_seed(k)
    perm = np.random.default_rng(k).permutation(tr); nva = int(0.15 * len(perm)); va, tr2 = perm[:nva], perm[nva:]
    sc = StandardScaler().fit(X[tr2][:, :4]); f = lambda A: np.hstack([sc.transform(A[:, :4]), A[:, 4:]]).astype(np.float32)
    m = mlp(); m.fit(f(X[tr2]), y[tr2], validation_data=(f(X[va]), y[va]), epochs=60, batch_size=128, verbose=0,
                     callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)])
    def mc(A):
        P = np.stack([m(f(A), training=True).numpy().ravel() for _ in range(30)]); return P.mean(0), P.std(0)
    _, sv = mc(X[va]); lo, hi = np.percentile(sv, 33), np.percentile(sv, 67); lo_hi.append((float(lo), float(hi)))
    mu[te], sd[te] = mc(X[te])
    for i in te:
        r = "LOW" if mu[i] < .4 else ("MEDIUM" if mu[i] < .6 else "HIGH"); u = "LOW" if sd[i] <= lo else ("HIGH" if sd[i] >= hi else "MEDIUM")
        act[i] = M.get((r, u), "NORMAL")
out["mc_dropout_mlp"] = {"accuracy": float(accuracy_score(y, mu > .5)), "auc": float(roc_auc_score(y, mu)), "ece": ece(y, mu),
    "brier": float(np.mean((mu - y) ** 2)), "spearman_kappa_vs_abs_error": float(spearmanr(sd, np.abs(mu - y))[0]),
    "kappa_thresholds_per_fold": lo_hi, "accuracy_by_fruit": {fr: float(accuracy_score(y[fruit == fr], mu[fruit == fr] > .5)) for fr in np.unique(fruit)}}
q = np.quantile(sd, [1/3, 2/3]); band = np.where(sd <= q[0], "low", np.where(sd >= q[1], "high", "mid"))
out["error_rate_by_kappa_tercile"] = {b: float(np.mean((mu[band == b] > .5) != y[band == b])) for b in ("low", "mid", "high")}
out["decision_actions_real_rows"] = {a: {"n": int((act == a).sum()), "share_truly_bad": float(y[act == a].mean())} for a in ("NORMAL", "MONITOR", "WARN", "REROUTE") if (act == a).any()}
print(json.dumps(out, indent=2)); (BASE / "docs" / "real_data_validation_results.json").write_text(json.dumps(out, indent=2))
