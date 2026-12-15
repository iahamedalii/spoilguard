"""
Experiment 3: Calibration and uncertainty quality of the MC Dropout model.

Reports on the held-out test set (labels = reference-classifier labels, as in the paper):
  - ECE (10 equal-width bins), Brier score, NLL: raw MC mean vs temperature scaling vs isotonic regression
    (the post-hoc calibrators are fitted on the VALIDATION set only)
  - Interval coverage: how often rho +- 1.96*kappa contains the reference risk, and the mean interval width
  - Does kappa mean anything? Spearman correlation between kappa and the absolute error, and AUROC of kappa
    for detecting windows whose error exceeds 0.1

Run:  python ml/src/15_calibration_methods.py
"""
import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
from pathlib import Path
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "ml" / "src"))
from mc_dropout import load_mc_model, mc_dropout_predict

DATA = BASE / "data" / "processed"
DOCS = BASE / "docs"
EPS = 1e-6


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < bins - 1 else (p >= lo) & (p <= hi)
        if m.sum():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def nll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return expit(z)


def main():
    d = np.load(DATA / "lstm_sequences.npz")
    X_val, ylab_val = d["X_val"], d["ylab_val"]
    X_test, y_test, ylab_test = d["X_test"], d["y_test"], d["ylab_test"]
    model = load_mc_model()
    tf.random.set_seed(2026)
    mu_val, sd_val, _ = mc_dropout_predict(model, X_val, 30)
    mu, sd, _ = mc_dropout_predict(model, X_test, 30)

    out = {}
    out["raw_mc_mean"] = {"ece": ece(ylab_test, mu), "brier": brier(ylab_test, mu), "nll": nll(ylab_test, mu)}

    # temperature scaling, fitted on validation
    res = minimize_scalar(lambda T: nll(ylab_val, sigmoid(logit(mu_val) / T)), bounds=(0.001, 20), method="bounded")
    T = float(res.x)
    p_ts = sigmoid(logit(mu) / T)
    out["temperature_scaling"] = {"T": T, "T_hit_lower_bound": bool(T < 0.0015), "ece": ece(ylab_test, p_ts), "brier": brier(ylab_test, p_ts), "nll": nll(ylab_test, p_ts)}

    # isotonic regression, fitted on validation
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(mu_val, ylab_val)
    p_iso = iso.predict(mu)
    out["isotonic_regression"] = {"ece": ece(ylab_test, p_iso), "brier": brier(ylab_test, p_iso), "nll": nll(ylab_test, p_iso)}

    # interval coverage of the reference risk
    for z, name in ((1.0, "68%"), (1.96, "95%")):
        lo, hi = mu - z * sd, mu + z * sd
        out[f"interval_{name}"] = {"coverage_of_reference_risk": float(np.mean((y_test >= lo) & (y_test <= hi))),
                                   "mean_width": float(np.mean(hi - lo))}

    # is kappa informative about error?
    err = np.abs(mu - y_test)
    rho, _ = spearmanr(sd, err)
    out["uncertainty_quality"] = {
        "spearman_kappa_vs_abs_error": float(rho),
        "auroc_kappa_detects_error_gt_0.1": float(roc_auc_score(err > 0.1, sd)) if (err > 0.1).any() and (err <= 0.1).any() else None,
        "share_of_windows_with_error_gt_0.1": float(np.mean(err > 0.1)),
        "mean_abs_error": float(err.mean()),
    }

    print(json.dumps(out, indent=2))
    (DOCS / "calibration_methods_results.json").write_text(json.dumps(out, indent=2))
    print("Saved ->", DOCS / "calibration_methods_results.json")


if __name__ == "__main__":
    main()
