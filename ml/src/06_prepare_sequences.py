"""
Milestone 4, Part B (data prep): Build sliding-window sequences for the LSTM.

Window = last 12 timesteps (2 hours of readings). Target = spoilage_risk_reference
at the last timestep of the window. This mirrors real deployment: each new
sensor reading arrives -> take the last 12 readings -> predict risk now.

Windows are built strictly within a single shipment (never crossing shipment
boundaries) and strictly within its train/val/test split -- no leakage.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib

BASE = Path(__file__).resolve().parents[2]
DATA_DIR = BASE / "data" / "processed"
MODEL_DIR = BASE / "ml" / "models"

NUMERIC = [
    "temperature_c", "humidity_pct", "light_lux", "co2_ppm",
    "temp_change_rate", "temp_moving_avg", "max_temp_exposure",
    "time_outside_safe_range_minutes", "cumulative_thermal_exposure",
    "humidity_change_rate", "delivery_delay_hours", "distance_remaining_km",
]
FRUITS = ["Orange", "Pineapple", "Banana", "Tomato"]
WINDOW = 12


def make_windows(df, scaler, fit_scaler=False):
    df = df.copy()
    if fit_scaler:
        scaler.fit(df[NUMERIC])
    scaled = scaler.transform(df[NUMERIC])
    for i, col in enumerate(NUMERIC):
        df[col] = scaled[:, i]
    for fruit in FRUITS:
        df[f"fruit_{fruit}"] = (df["fruit_type"] == fruit).astype(float)

    feature_cols = NUMERIC + [f"fruit_{f}" for f in FRUITS]

    X, y, y_label, shipment_ids, is_fault = [], [], [], [], []
    for sid, g in df.groupby("shipment_id"):
        g = g.sort_values("timestep").reset_index(drop=True)
        if len(g) < WINDOW:
            continue
        feats = g[feature_cols].values
        risk = g["spoilage_risk_reference"].values
        label = g["spoilage_label"].values
        fault = g["is_sensor_fault"].values
        for end in range(WINDOW - 1, len(g)):
            start = end - WINDOW + 1
            X.append(feats[start:end + 1])
            y.append(risk[end])
            y_label.append(label[end])
            shipment_ids.append(sid)
            is_fault.append(fault[end])

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32),
        np.array(y_label, dtype=np.int32),
        np.array(shipment_ids),
        np.array(is_fault, dtype=bool),
        feature_cols,
    )


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    scaler = StandardScaler()
    X_train, y_train, ylab_train, sid_train, fault_train, feat_cols = make_windows(train, scaler, fit_scaler=True)
    X_val, y_val, ylab_val, sid_val, fault_val, _ = make_windows(val, scaler)
    X_test, y_test, ylab_test, sid_test, fault_test, _ = make_windows(test, scaler)

    joblib.dump(scaler, MODEL_DIR / "lstm_feature_scaler.joblib")
    joblib.dump(feat_cols, MODEL_DIR / "lstm_feature_columns.joblib")

    np.savez_compressed(
        DATA_DIR / "lstm_sequences.npz",
        X_train=X_train, y_train=y_train, ylab_train=ylab_train,
        X_val=X_val, y_val=y_val, ylab_val=ylab_val,
        X_test=X_test, y_test=y_test, ylab_test=ylab_test, fault_test=fault_test,
    )

    print(f"Train windows: {X_train.shape}  |  Val: {X_val.shape}  |  Test: {X_test.shape}")
    print(f"Feature columns ({len(feat_cols)}): {feat_cols}")
    print(f"Saved -> {DATA_DIR / 'lstm_sequences.npz'}")

if __name__ == "__main__":
    main()
