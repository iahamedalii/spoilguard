"""
In-process ML serving (Section 3.3: model serving as a Python function
import, not a separate model server -- appropriate at this scale).

Loads the trained LSTM, feature scaler, Isolation Forest, and transport
graph ONCE at import time (module-level singletons), and exposes simple
functions the API routes call directly.
"""
import sys
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

BASE = Path(__file__).resolve().parents[3]  # backend/app/services -> project root
ML_SRC = BASE / "ml" / "src"
ML_MODELS = BASE / "ml" / "models"
DATA_DIR = BASE / "data" / "processed"

sys.path.insert(0, str(ML_SRC))
from mc_dropout import load_mc_model, mc_dropout_predict, mc_dropout_predict_fast, classify_confidence  # noqa: E402
from app.services.decision_engine import decide, decide_with_hysteresis  # noqa: E402
from app.services.routing import load_graph, load_warehouses, find_best_reroute  # noqa: E402

NUMERIC = [
    "temperature_c", "humidity_pct", "light_lux", "co2_ppm",
    "temp_change_rate", "temp_moving_avg", "max_temp_exposure",
    "time_outside_safe_range_minutes", "cumulative_thermal_exposure",
    "humidity_change_rate", "delivery_delay_hours", "distance_remaining_km",
]
FRUITS = ["Orange", "Pineapple", "Banana", "Tomato"]
WINDOW = 12
MC_PASSES = 30

# --- Load everything once ---
_lstm_model = None
_scaler = None
_feature_cols = None
_iso_forest = None
_transport_graph = None
_warehouses = None
_reference_clf = None


def _lazy_load():
    global _lstm_model, _scaler, _feature_cols, _iso_forest, _transport_graph, _warehouses, _reference_clf
    if _lstm_model is None:
        _lstm_model = load_mc_model()
        _scaler = joblib.load(ML_MODELS / "lstm_feature_scaler.joblib")
        _feature_cols = joblib.load(ML_MODELS / "lstm_feature_columns.joblib")
        _iso_forest = joblib.load(ML_MODELS / "sensor_anomaly_isoforest.joblib")
        _transport_graph = load_graph()
        _warehouses = load_warehouses()
        _reference_clf = joblib.load(ML_MODELS / "reference_classifier.joblib")
        # warm-up: build the compiled batched MC Dropout function once, so the first live request is not slow
        mc_dropout_predict_fast(_lstm_model, np.zeros((1, WINDOW, len(_feature_cols)), dtype=np.float32), MC_PASSES)


def engineer_features(readings_df):
    """readings_df: chronological sensor_readings rows (>=1) for one shipment,
    with columns temperature_c, humidity_pct, light_lux, co2_ppm, fruit_type,
    delivery_delay_hours, distance_remaining_km. Computes the same derived
    features as Milestone 2's pipeline, on live streamed data."""
    df = readings_df.sort_values("timestamp").reset_index(drop=True)
    df["temp_change_rate"] = df["temperature_c"].diff().fillna(0) / (10 / 60)
    df["temp_moving_avg"] = df["temperature_c"].rolling(6, min_periods=1).mean()
    df["max_temp_exposure"] = df["temperature_c"].cummax()
    df["humidity_change_rate"] = df["humidity_pct"].diff().fillna(0) / (10 / 60)

    # safe range: fixed reasonable default per fruit (mirrors Milestone 2's
    # 5th-95th percentile approach on real "Good" data)
    safe_hi = {"Orange": 26.0, "Pineapple": 26.5, "Banana": 25.5, "Tomato": 26.0}
    hi = safe_hi.get(df["fruit_type"].iloc[0], 26.0)
    outside = df["temperature_c"] > hi
    df["time_outside_safe_range_minutes"] = (outside.astype(int) * 10).cumsum()
    excess = (df["temperature_c"] - hi).clip(lower=0)
    df["cumulative_thermal_exposure"] = (excess * (10 / 60)).cumsum()
    return df


def check_sensor_fault(latest_row, recent_rows):
    """Rule layer + IsoForest layer from Milestone 6, applied to one live reading."""
    _lazy_load()
    t = latest_row["temperature_c"]
    h = latest_row["humidity_pct"]
    l = latest_row["light_lux"]
    c = latest_row["co2_ppm"]

    implausible = (t < -25 or t > 60 or h < 0 or h > 100 or l < 0 or c < 0)

    stuck = False
    if len(recent_rows) >= 3:
        last3 = recent_rows["temperature_c"].tail(3).values
        stuck = bool(np.ptp(last3) < 1e-9)

    if implausible or stuck:
        return True

    if len(recent_rows) >= 2:
        window_std = recent_rows["temperature_c"].tail(5).std()
        jump = abs(recent_rows["temperature_c"].iloc[-1] - recent_rows["temperature_c"].iloc[-2]) if len(recent_rows) >= 2 else 0
        zscore = jump / (window_std + 0.1) if not np.isnan(window_std) else 0
        humidity_rate = latest_row.get("humidity_change_rate", 0)
        pred = _iso_forest.predict([[zscore, humidity_rate]])
        return bool(pred[0] == -1)

    return False


def predict_risk(engineered_window_df):
    """engineered_window_df: last up-to-12 engineered rows for one shipment.
    Returns (mean_risk, uncertainty, confidence_level)."""
    _lazy_load()
    df = engineered_window_df.tail(WINDOW).copy()
    if len(df) < WINDOW:
        pad = pd.concat([df.iloc[[0]]] * (WINDOW - len(df)), ignore_index=True)
        df = pd.concat([pad, df], ignore_index=True)

    scaled = _scaler.transform(df[NUMERIC])
    for i, col in enumerate(NUMERIC):
        df[col] = scaled[:, i]
    for fruit in FRUITS:
        df[f"fruit_{fruit}"] = (df["fruit_type"] == fruit).astype(float)

    X = df[_feature_cols].values.reshape(1, WINDOW, len(_feature_cols)).astype(np.float32)
    mean_risk, uncertainty, _ = mc_dropout_predict_fast(_lstm_model, X, n_passes=MC_PASSES)

    low_thresh, high_thresh = 0.0014, 0.0254
    confidence = classify_confidence(uncertainty, low_thresh, high_thresh)[0]
    return float(mean_risk[0]), float(uncertainty[0]), str(confidence)


def make_decision(spoilage_risk, uncertainty, is_sensor_fault, prior_history=None):
    if prior_history is None:
        return decide(spoilage_risk, uncertainty, is_sensor_fault)
    return decide_with_hysteresis(spoilage_risk, uncertainty, is_sensor_fault, prior_history)


def get_reroute(current_node, original_destination_node):
    _lazy_load()
    return find_best_reroute(_transport_graph, _warehouses, current_node, original_destination_node)


def get_warehouses():
    _lazy_load()
    return _warehouses