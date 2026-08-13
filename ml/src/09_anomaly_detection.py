"""
Milestone 6: Sensor anomaly detection.

Two layers, combined:
  1. RULE-BASED: physically implausible values (temperature/humidity outside
     any plausible cold-chain range) and "stuck sensor" detection (identical
     reading repeated for >=3 consecutive timesteps with zero variance).
     Catches obvious hard failures with no training needed.
  2. ISOLATION FOREST: trained on rate-of-change features from readings NOT
     flagged by the rules, to catch subtler anomalies (e.g. spikes that are
     individually plausible but inconsistent with recent trend).

Evaluated against the REAL injected fault labels (is_sensor_fault) from
Milestone 2's simulator -- not just eyeballed.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import joblib

BASE = Path(__file__).resolve().parents[2]
DATA_DIR = BASE / "data" / "processed"
MODEL_DIR = BASE / "ml" / "models"
DOCS_DIR = BASE / "docs"

# Physically implausible ranges for a cold-chain shipment (wide margins --
# these should only catch genuine sensor malfunction, not extreme-but-real
# conditions like a failed cooling unit)
TEMP_MIN, TEMP_MAX = -25.0, 60.0
HUMIDITY_MIN, HUMIDITY_MAX = 0.0, 100.0
LIGHT_MIN = 0.0
CO2_MIN = 0.0
STUCK_WINDOW = 3  # consecutive identical readings to flag as "stuck"


def rule_based_flags(df):
    """Vectorized rule checks per shipment (stuck-value check needs
    shipment-level sequential context)."""
    implausible = (
        (df["temperature_c"] < TEMP_MIN) | (df["temperature_c"] > TEMP_MAX) |
        (df["humidity_pct"] < HUMIDITY_MIN) | (df["humidity_pct"] > HUMIDITY_MAX) |
        (df["light_lux"] < LIGHT_MIN) | (df["co2_ppm"] < CO2_MIN)
    )

    stuck_flags = pd.Series(False, index=df.index)
    for sid, g in df.groupby("shipment_id"):
        g = g.sort_values("timestep")
        same_as_prev = g["temperature_c"].diff().abs() < 1e-9
        # flag runs of >= STUCK_WINDOW consecutive identical readings
        run_id = (~same_as_prev).cumsum()
        run_lengths = same_as_prev.groupby(run_id).transform("sum")
        stuck = same_as_prev & (run_lengths >= (STUCK_WINDOW - 1))
        stuck_flags.loc[g.index] = stuck

    return implausible | stuck_flags


def add_jump_zscore(df, window=5):
    """Distinguishes smooth genuine drift from erratic sensor jumps: a
    real cooling-failure drift raises temperature steadily, so each step's
    change is small relative to the recent local volatility (which is
    itself elevated during drift). A sensor glitch (stuck-then-spike) is
    large relative to whatever the recent local volatility was, because
    it's an abrupt discontinuity, not a continuation of the trend."""
    df = df.copy()
    zscores = pd.Series(0.0, index=df.index)
    for sid, g in df.groupby("shipment_id"):
        g = g.sort_values("timestep")
        rolling_std = g["temperature_c"].rolling(window, min_periods=2).std().shift(1)
        jump = g["temperature_c"].diff().abs()
        z = jump / (rolling_std + 0.1)  # +0.1 epsilon avoids divide-by-near-zero
        zscores.loc[g.index] = z.fillna(0)
    df["temp_jump_zscore"] = zscores
    return df


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    train = add_jump_zscore(train)
    test = add_jump_zscore(test)

    # --- Layer 1: rule-based ---
    train["rule_flag"] = rule_based_flags(train)
    test["rule_flag"] = rule_based_flags(test)

    print("=== Layer 1: Rule-based flags ===")
    print(f"Train: {train['rule_flag'].sum()} flagged / {len(train)} rows")
    print(f"Test:  {test['rule_flag'].sum()} flagged / {len(test)} rows")

    # --- Layer 2: Isolation Forest on the jump z-score + rate-of-change,
    # trained on rows the rules did NOT already catch ---
    feature_cols = ["temp_jump_zscore", "humidity_change_rate"]
    train_clean = train[~train["rule_flag"]]

    iso = IsolationForest(
        n_estimators=200, contamination=0.01, random_state=42, n_jobs=-1
    )
    iso.fit(train_clean[feature_cols])

    test["iso_flag"] = iso.predict(test[feature_cols]) == -1  # -1 = anomaly

    test["predicted_fault"] = test["rule_flag"] | test["iso_flag"]

    # --- Evaluate against REAL injected fault ground truth ---
    y_true = test["is_sensor_fault"].astype(bool)
    y_pred = test["predicted_fault"]

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print("\n=== Evaluation against real injected sensor faults (test set) ===")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print("Confusion matrix [[TN,FP],[FN,TP]]:")
    print(cm)

    # Breakdown: how much did each layer contribute?
    rule_only_catches = (test["rule_flag"] & y_true).sum()
    iso_only_catches = (test["iso_flag"] & ~test["rule_flag"] & y_true).sum()
    total_real_faults = y_true.sum()
    print(f"\nOf {total_real_faults} real fault rows in test set:")
    print(f"  caught by rules:            {rule_only_catches}")
    print(f"  caught additionally by IsoForest: {iso_only_catches}")
    print(f"  missed by both:              {total_real_faults - rule_only_catches - iso_only_catches}")

    joblib.dump(iso, MODEL_DIR / "sensor_anomaly_isoforest.joblib")

    results = {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        "rule_only_catches": int(rule_only_catches),
        "isoforest_additional_catches": int(iso_only_catches),
        "total_real_faults_test_set": int(total_real_faults),
        "rule_thresholds": {
            "temp_range_c": [TEMP_MIN, TEMP_MAX],
            "humidity_range_pct": [HUMIDITY_MIN, HUMIDITY_MAX],
            "stuck_window_steps": STUCK_WINDOW,
        },
    }
    with open(DOCS_DIR / "anomaly_detection_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {DOCS_DIR / 'anomaly_detection_results.json'}")
    print(f"Saved model -> {MODEL_DIR / 'sensor_anomaly_isoforest.joblib'}")

if __name__ == "__main__":
    main()
