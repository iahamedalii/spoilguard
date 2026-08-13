"""
Milestone 7: Verify the decision engine against REAL model outputs --
not hypothetical inputs. Runs MC Dropout predictions + the anomaly detector
from Milestones 5-6 on the real test set, feeds the results through
decide(), and reports the action distribution + spot-checks specific cases.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "ml" / "src"))
sys.path.insert(0, str(BASE / "backend"))

from mc_dropout import load_mc_model, mc_dropout_predict
from app.services.decision_engine import decide

DATA_DIR = BASE / "data" / "processed"


def main():
    data = np.load(DATA_DIR / "lstm_sequences.npz")
    X_test, ylab_test, fault_test = data["X_test"], data["ylab_test"], data["fault_test"]

    model = load_mc_model()
    mean_risk, uncertainty, _ = mc_dropout_predict(model, X_test, n_passes=30)

    actions = []
    for risk, unc, fault in zip(mean_risk, uncertainty, fault_test):
        d = decide(float(risk), float(unc), bool(fault))
        actions.append(d.action)

    actions = pd.Series(actions)
    print("=== Decision Engine: action distribution on real test-set predictions ===")
    print(actions.value_counts())
    print(f"\nTotal predictions: {len(actions)}")

    # Sanity checks
    print("\n=== Spot checks ===")
    fault_idx = np.where(fault_test)[0]
    if len(fault_idx) > 0:
        i = fault_idx[0]
        d = decide(float(mean_risk[i]), float(uncertainty[i]), True)
        print(f"Sensor-fault row -> action={d.action} (expect FLAG_SENSOR_FAULT): {'PASS' if d.action == 'FLAG_SENSOR_FAULT' else 'FAIL'}")

    high_risk_idx = np.argsort(-mean_risk)[:5]
    print("\nTop 5 highest-risk real predictions:")
    for i in high_risk_idx:
        d = decide(float(mean_risk[i]), float(uncertainty[i]), bool(fault_test[i]))
        print(f"  risk={mean_risk[i]:.3f}  uncertainty={uncertainty[i]:.4f}  -> {d.action}  ({d.risk_level}/{d.uncertainty_level})")

    low_risk_idx = np.argsort(mean_risk)[:5]
    print("\nTop 5 lowest-risk real predictions:")
    for i in low_risk_idx:
        d = decide(float(mean_risk[i]), float(uncertainty[i]), bool(fault_test[i]))
        print(f"  risk={mean_risk[i]:.3f}  uncertainty={uncertainty[i]:.4f}  -> {d.action}  ({d.risk_level}/{d.uncertainty_level})")

if __name__ == "__main__":
    main()
