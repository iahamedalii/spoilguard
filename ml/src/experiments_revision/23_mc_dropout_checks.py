"""
Experiment 11: MC Dropout checks (reviewers 1.4 and 2.5).
 (a) number of passes: how often does an N-pass estimate give the same ACTION as an independent 100-pass reference?
 (b) the kappa thresholds (0.0014, 0.0254) across produce types, input-noise levels and sensor-fault windows
 (c) calibration (ECE) per produce type
 (d) sensitivity of the rerouting policy to the lower kappa threshold
Run:  python ml/src/23_mc_dropout_checks.py
"""
import os, sys, json, importlib.util
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, tensorflow as tf
from pathlib import Path
BASE = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(BASE / "ml" / "src"))
from mc_dropout import load_mc_model
spec = importlib.util.spec_from_file_location("pc", BASE / "ml" / "src" / "13_policy_comparison.py"); pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
d = np.load(BASE / "data" / "processed" / "lstm_sequences.npz"); X, lab, fault, y = d["X_test"], d["ylab_test"], d["fault_test"], d["y_test"]
m = load_mc_model(); STEPS = 49; n = len(X) // STEPS
def passes(A, k, seed):
    tf.random.set_seed(seed); return np.stack([m(A, training=True).numpy().ravel() for _ in range(k)])
def ece(yv, p, bins=10):
    e = np.linspace(0, 1, bins + 1); t = 0.0
    for i in range(bins):
        mk = (p >= e[i]) & (p < e[i + 1]) if i < bins - 1 else (p >= e[i]) & (p <= e[i + 1])
        if mk.sum(): t += mk.mean() * abs(p[mk].mean() - yv[mk].mean())
    return float(t)
def acts(mu, sd): return np.array([pc.decide(a, b, c) for a, b, c in zip(mu, sd, fault)])
P = passes(X, 100, 1); R = passes(X, 100, 2)            # independent candidate and reference sets
ref_a = acts(R.mean(0), R.std(0)); out = {"a_action_agreement_with_100_pass_reference": {}}
for N in (10, 30, 50, 100):
    out["a_action_agreement_with_100_pass_reference"][str(N)] = float((acts(P[:N].mean(0), P[:N].std(0)) == ref_a).mean())
mu, sd = P[:30].mean(0), P[:30].std(0); band = np.where(sd <= 0.0014, "LOW", np.where(sd >= 0.0254, "HIGH", "MEDIUM"))
fr = np.array(["Orange", "Pineapple", "Banana", "Tomato"])[X[:, -1, 12:16].argmax(1)]
out["b_kappa_band_share_by_fruit"] = {f: {b: float((band[fr == f] == b).mean()) for b in ("LOW", "MEDIUM", "HIGH")} for f in np.unique(fr)}
out["c_ece_by_fruit"] = {f: ece(lab[fr == f], mu[fr == f]) for f in np.unique(fr)}
out["b_kappa_band_share_fault_vs_clean_windows"] = {k: {b: float((band[sel] == b).mean()) for b in ("LOW", "MEDIUM", "HIGH")} for k, sel in (("fault", fault), ("clean", ~fault))}
rng = np.random.default_rng(9); out["b_kappa_band_share_under_noise"] = {"0.0": {b: float((band == b).mean()) for b in ("LOW", "MEDIUM", "HIGH")}}
for s in (0.25, 0.5, 1.0):
    Xn = X.copy(); Xn[:, :, :12] += rng.normal(0, s, Xn[:, :, :12].shape).astype(np.float32)
    sn = passes(Xn, 30, 3).std(0); b2 = np.where(sn <= 0.0014, "LOW", np.where(sn >= 0.0254, "HIGH", "MEDIUM"))
    out["b_kappa_band_share_under_noise"][str(s)] = {b: float((b2 == bb).mean()) for bb, b in ((b, b) for b in ("LOW", "MEDIUM", "HIGH"))}
mu3, sd3 = mu.reshape(n, STEPS), sd.reshape(n, STEPS); lb, fl = lab.reshape(n, STEPS), fault.reshape(n, STEPS); out["d_threshold_sensitivity"] = {}
for ul in (0.0007, 0.0014, 0.0028, 0.0056):
    for kind in ("risk_unc", "risk_unc_hyst"):
        r = pc.metrics(pc.policy_states(mu3, sd3, fl, kind, 0.6, ul), lb, fl)
        out["d_threshold_sensitivity"][f"{kind}_unc_lo_{ul}"] = {k: r[k] for k in ("flips_per_shipment", "route_computations(episodes)", "recall_vs_reference_label")}
print(json.dumps(out, indent=1)); (BASE / "docs" / "mc_dropout_checks_results.json").write_text(json.dumps(out, indent=2))
