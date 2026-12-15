"""
Experiment 1: Does hysteresis fix route oscillation? (answers the Table VII problem)

Compares four rerouting policies on the SAME MC Dropout predictions of the held-out test set:
  1. risk-only                       REROUTE when risk >= 0.60                      (paper's naive baseline)
  2. risk + uncertainty              REROUTE when risk >= 0.60 and kappa <= 0.0014  (paper's confidence-gated engine)
  3. risk-only + hysteresis          enter after M consecutive high-risk readings, leave after K consecutive low
  4. risk + uncertainty + hysteresis uncertainty gates ENTRY only; once rerouting, a noisy kappa cannot cancel it

Metrics are repeated over several independent MC Dropout runs (mean +- std), because MC Dropout is stochastic.
Hysteresis settings (M=2, K=2) were fixed in advance, NOT tuned on the test set; a sensitivity grid is also reported.

Run:  python ml/src/13_policy_comparison.py
"""
import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "ml" / "src"))
from mc_dropout import load_mc_model, mc_dropout_predict

DATA = BASE / "data" / "processed"
DOCS = BASE / "docs"

STEPS = 49              # 60 timesteps - 12 window + 1 windows per shipment
RISK_HI = 0.60
UNC_LO = 0.0014
ENTER_M, EXIT_K = 2, 2
N_RUNS = 5


def policy_states(mu, sd, fault, kind, risk_hi=RISK_HI, unc_lo=UNC_LO, m=ENTER_M, k=EXIT_K):
    """mu, sd, fault: arrays of shape (n_ships, STEPS). Returns bool array: is the shipment in REROUTE?"""
    n, T = mu.shape
    out = np.zeros((n, T), dtype=bool)
    for i in range(n):
        in_reroute, enter_run, exit_run = False, 0, 0
        for t in range(T):
            f = fault[i, t]
            high = mu[i, t] >= risk_hi
            confident_high = high and sd[i, t] <= unc_lo
            if kind == "risk_only":
                out[i, t] = high and not f
            elif kind == "risk_unc":
                out[i, t] = confident_high and not f
            else:
                if f:                       # faulty reading carries no information: hold the current state
                    out[i, t] = in_reroute
                    continue
                cond_enter = high if kind == "risk_hyst" else confident_high
                if not in_reroute:
                    enter_run = enter_run + 1 if cond_enter else 0
                    if enter_run >= m:
                        in_reroute, exit_run = True, 0
                else:
                    exit_run = exit_run + 1 if not high else 0   # kappa is ignored once rerouting
                    if exit_run >= k:
                        in_reroute, enter_run = False, 0
                out[i, t] = in_reroute
    return out


MATRIX = {("HIGH", "LOW"): "REROUTE", ("HIGH", "MEDIUM"): "WARN", ("HIGH", "HIGH"): "MONITOR",
          ("MEDIUM", "LOW"): "WARN", ("MEDIUM", "MEDIUM"): "MONITOR", ("MEDIUM", "HIGH"): "MONITOR",
          ("LOW", "LOW"): "NORMAL", ("LOW", "MEDIUM"): "NORMAL", ("LOW", "HIGH"): "NORMAL"}


def decide(r, u, fault):
    """Same matrix and thresholds as decision_engine.py (risk 0.40/0.60, uncertainty 0.0014/0.0254)."""
    if fault:
        return "FLAG_SENSOR_FAULT"
    rl = "LOW" if r < 0.40 else ("MEDIUM" if r < 0.60 else "HIGH")
    ul = "LOW" if u <= 0.0014 else ("HIGH" if u >= 0.0254 else "MEDIUM")
    return MATRIX[(rl, ul)]


def alert_coverage(mu, sd, fault, label):
    """Of the shipments that truly reach the spoiled label, how many get at least one alert from the
    paper's decision engine (WARN or REROUTE; or any of MONITOR/WARN/REROUTE), and how late is the first one?"""
    n, T = mu.shape
    spoiled_ships = [i for i in range(n) if (label[i] == 1).any()]
    res = {"spoiled_shipments": len(spoiled_ships)}
    for name, acts in (("warn_or_reroute", ("WARN", "REROUTE")), ("monitor_warn_or_reroute", ("MONITOR", "WARN", "REROUTE"))):
        covered, delays = 0, []
        for i in spoiled_ships:
            first_true = int(np.where(label[i] == 1)[0][0])
            hits = [t for t in range(T) if decide(mu[i, t], sd[i, t], fault[i, t]) in acts]
            if hits:
                covered += 1
                delays.append(max(0, hits[0] - first_true))
        res[name + "_coverage"] = covered / max(1, len(spoiled_ships))
        res[name + "_mean_delay_steps"] = float(np.mean(delays)) if delays else float("nan")
    return res


def metrics(R, label, fault):
    n, T = R.shape
    flips = (R[:, 1:] != R[:, :-1]).sum(1)
    entries = ((R[:, 1:]) & (~R[:, :-1])).sum(1) + R[:, 0]
    valid = ~fault
    reroute_readings = int(R.sum())
    precision = float(label[R].mean()) if reroute_readings else float("nan")
    recall = float((R & valid & (label == 1)).sum() / max(1, (valid & (label == 1)).sum()))
    delays, missed = [], 0
    for i in range(n):
        spoiled = np.where(label[i] == 1)[0]
        if len(spoiled) == 0:
            continue
        entered = np.where(R[i])[0]
        if len(entered) == 0:
            missed += 1
        else:
            delays.append(max(0, int(entered[0] - spoiled[0])))
    return {
        "reroute_readings": reroute_readings,
        "route_computations(episodes)": int(entries.sum()),
        "flips_per_shipment": float(flips.mean()),
        "shipments_rerouted": int(R.any(1).sum()),
        "precision_vs_reference_label": precision,
        "recall_vs_reference_label": recall,
        "mean_detection_delay_steps": float(np.mean(delays)) if delays else float("nan"),
        "spoiled_shipments_never_rerouted": missed,
    }


def main():
    d = np.load(DATA / "lstm_sequences.npz")
    X, label, fault = d["X_test"], d["ylab_test"], d["fault_test"]
    n = len(X) // STEPS
    label = label.reshape(n, STEPS)
    fault = fault.reshape(n, STEPS)
    model = load_mc_model()

    runs = []
    for r in range(N_RUNS):
        tf.random.set_seed(1000 + r)
        mu, sd, _ = mc_dropout_predict(model, X, n_passes=30)
        runs.append((mu.reshape(n, STEPS), sd.reshape(n, STEPS)))
        print(f"MC run {r + 1}/{N_RUNS} done")

    kinds = {
        "1. risk-only (paper baseline)": "risk_only",
        "2. risk + uncertainty (paper engine)": "risk_unc",
        "3. risk-only + hysteresis": "risk_hyst",
        "4. risk + uncertainty + hysteresis": "risk_unc_hyst",
    }
    results = {}
    for name, kind in kinds.items():
        per_run = [metrics(policy_states(mu, sd, fault, kind), label, fault) for mu, sd in runs]
        results[name] = {k: (float(np.nanmean([p[k] for p in per_run])), float(np.nanstd([p[k] for p in per_run])))
                         for k in per_run[0]}

    cov = [alert_coverage(mu, sd, fault, label) for mu, sd in runs]
    coverage = {k: float(np.mean([c[k] for c in cov])) for k in cov[0]}
    print("\n=== Alert coverage of the paper's decision engine (spoiled shipments) ===")
    for k, v in coverage.items():
        print(f"   {k:36s} {v:.3f}")
    results["alert_coverage_of_paper_engine"] = coverage

    print("\n=== Policy comparison (mean +- std over %d MC runs, 120 test shipments) ===" % N_RUNS)
    for name, res in results.items():
        if name.startswith("alert"):
            continue
        print(name)
        for k, (mean, std) in res.items():
            print(f"   {k:36s} {mean:10.3f} +- {std:.3f}")

    # Sensitivity of policy 2 and 4 to the two thresholds
    sens = []
    for risk_hi in (0.5, 0.6, 0.7):
        for unc_lo in (0.0007, 0.0014, 0.0028, 0.0056):
            row = {"risk_hi": risk_hi, "unc_lo": unc_lo}
            for tag, kind in (("risk+unc", "risk_unc"), ("risk+unc+hyst", "risk_unc_hyst")):
                ms = [metrics(policy_states(mu, sd, fault, kind, risk_hi, unc_lo), label, fault) for mu, sd in runs]
                row[tag + "_flips_per_ship"] = float(np.mean([m["flips_per_shipment"] for m in ms]))
                row[tag + "_episodes"] = float(np.mean([m["route_computations(episodes)"] for m in ms]))
                row[tag + "_recall"] = float(np.mean([m["recall_vs_reference_label"] for m in ms]))
            sens.append(row)
    print("\n=== Threshold sensitivity (means over runs) ===")
    for row in sens:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    (DOCS / "policy_comparison_results.json").write_text(json.dumps({"policies": results, "sensitivity": sens,
        "settings": {"enter_m": ENTER_M, "exit_k": EXIT_K, "n_mc_runs": N_RUNS, "risk_hi": RISK_HI, "unc_lo": UNC_LO}}, indent=2))
    print("\nSaved ->", DOCS / "policy_comparison_results.json")


if __name__ == "__main__":
    main()
