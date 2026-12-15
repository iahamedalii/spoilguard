"""
Experiment 6: Does uncertainty gating protect against unreliable inputs? (tests the paper's core claim)

On clean simulated data every reference label is a noise-free function of the readings, so a risk-only policy is never
"wrong" and uncertainty gating cannot show a benefit. Here Gaussian noise of standard deviation SIGMA (in standardised
units) is added to the 12 numeric input channels of every test window, while the ground-truth labels stay those of the
CLEAN data. A false reroute is a REROUTE reading whose clean label is 0.

Policies are those of 13_policy_comparison.py. Run:  python ml/src/18_noise_robustness.py
"""
import os, sys, json, importlib.util
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "ml" / "src"))
from mc_dropout import load_mc_model, mc_dropout_predict

spec = importlib.util.spec_from_file_location("pc", BASE / "ml" / "src" / "13_policy_comparison.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

DATA = BASE / "data" / "processed"
DOCS = BASE / "docs"
STEPS, N_RUNS, N_NUMERIC = 49, 3, 12
SIGMAS = (0.0, 0.25, 0.5, 1.0)


def main():
    d = np.load(DATA / "lstm_sequences.npz")
    X, label, fault = d["X_test"], d["ylab_test"], d["fault_test"]
    n = len(X) // STEPS
    label, fault = label.reshape(n, STEPS), fault.reshape(n, STEPS)
    model = load_mc_model()
    rng = np.random.default_rng(5)

    kinds = {"risk-only": "risk_only", "risk+uncertainty": "risk_unc",
             "risk-only+hysteresis": "risk_hyst", "risk+uncertainty+hysteresis": "risk_unc_hyst"}
    results = {}
    for sigma in SIGMAS:
        per_kind = {k: [] for k in kinds}
        for r in range(N_RUNS):
            Xn = X.copy()
            if sigma > 0:
                Xn[:, :, :N_NUMERIC] += rng.normal(0, sigma, Xn[:, :, :N_NUMERIC].shape).astype(np.float32)
            tf.random.set_seed(300 + r)
            mu, sd, _ = mc_dropout_predict(model, Xn, n_passes=30)
            mu, sd = mu.reshape(n, STEPS), sd.reshape(n, STEPS)
            for name, kind in kinds.items():
                R = pc.policy_states(mu, sd, fault, kind)
                valid = ~fault
                false_rr = int((R & (label == 0)).sum())
                per_kind[name].append({
                    "reroute_readings": int(R.sum()),
                    "false_reroute_readings": false_rr,
                    "false_reroute_share": false_rr / max(1, int(R.sum())),
                    "recall": float((R & valid & (label == 1)).sum() / max(1, (valid & (label == 1)).sum())),
                    "flips_per_shipment": float((R[:, 1:] != R[:, :-1]).sum(1).mean()),
                })
        results[str(sigma)] = {name: {k: float(np.mean([p[k] for p in runs])) for k in runs[0]}
                               for name, runs in per_kind.items()}
        print(f"sigma={sigma}")
        for name, v in results[str(sigma)].items():
            print(f"   {name:30s}", {k: round(x, 3) for k, x in v.items()})

    (DOCS / "noise_robustness_results.json").write_text(json.dumps(results, indent=2))
    print("Saved ->", DOCS / "noise_robustness_results.json")


if __name__ == "__main__":
    main()
