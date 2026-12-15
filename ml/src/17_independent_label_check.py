"""
Experiment 5: Is the reference label physically sensible? (a check that does not use the Logistic Regression)

The paper's labels come from the Logistic Regression reference classifier. As an independent check we compute a
simple temperature-dependent quality-loss index (a Q10 rate model, a standard first-order shelf-life model):

    rate(T)  = Q10 ** ((T - T_ref) / 10)          rate = 1 at the reference temperature
    damage_t = sum over steps up to t of max(rate - 1, 0) * dt      (extra quality lost through heat, in hours)

T_ref is the 95th percentile temperature of the REAL 'Good' rows for that produce type (same safe range as
04_feature_engineering.py). Q10 is an ASSUMPTION (2 and 3 are shown); no spoilage threshold is assumed:
we only ask whether the reference risk and the model's risk rank readings in the same order as the damage index.

Reported on test shipments with no injected sensor fault, over all steps >= 11 (the first step with a full window):
  - Spearman correlation: reference risk vs damage index, and model risk (MC mean) vs damage index
  - AUROC of the model risk for 'damage above X hours' at a few values of X

Run:  python ml/src/17_independent_label_check.py
"""
import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "ml" / "src"))
from mc_dropout import load_mc_model, mc_dropout_predict

DATA = BASE / "data" / "processed"
DOCS = BASE / "docs"
STEPS, WINDOW, DT_H = 49, 12, 10 / 60


def main():
    clean = pd.read_csv(DATA / "fruit_spoilage_clean.csv")
    t_ref = clean[clean.spoilage_label == 0].groupby("fruit_type")["temperature_c"].quantile(0.95).to_dict()
    test = pd.read_csv(DATA / "test.csv").sort_values(["shipment_id", "timestep"]).reset_index(drop=True)

    d = np.load(DATA / "lstm_sequences.npz")
    model = load_mc_model()
    tf.random.set_seed(7)
    mu, _, _ = mc_dropout_predict(model, d["X_test"], 30)
    mu = mu.reshape(-1, STEPS)

    out = {"t_ref_per_fruit": {k: float(v) for k, v in t_ref.items()}}
    ships = sorted(test.shipment_id.unique())
    for q10 in (2.0, 3.0):
        dmg_all, ref_all, mod_all = [], [], []
        for i, sid in enumerate(ships):
            g = test[test.shipment_id == sid]
            if g["is_sensor_fault"].any():
                continue
            rate = q10 ** ((g["temperature_c"].values - t_ref[g["fruit_type"].iloc[0]]) / 10)
            damage = np.cumsum(np.maximum(rate - 1, 0) * DT_H)
            dmg_all.append(damage[WINDOW - 1:])
            ref_all.append(g["spoilage_risk_reference"].values[WINDOW - 1:])
            mod_all.append(mu[i])
        dmg, ref, mod = map(np.concatenate, (dmg_all, ref_all, mod_all))
        res = {
            "n_readings": int(len(dmg)),
            "spearman_reference_risk_vs_damage": float(spearmanr(ref, dmg)[0]),
            "spearman_model_risk_vs_damage": float(spearmanr(mod, dmg)[0]),
        }
        for x in (1.0, 5.0, 20.0):
            pos = dmg > x
            if pos.any() and (~pos).any():
                res[f"auroc_model_risk_for_damage_gt_{x:g}h"] = float(roc_auc_score(pos, mod))
                res[f"share_damage_gt_{x:g}h"] = float(pos.mean())
        out[f"Q10={q10:g}"] = res

    print(json.dumps(out, indent=2))
    (DOCS / "independent_label_check_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
