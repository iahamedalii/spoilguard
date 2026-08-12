"""Run gradient_boosting and xgboost separately (kept out of the main script's
single run to stay under the sandbox execution time limit); results merge
into the same baseline_comparison.json."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, f1_score, roc_auc_score
from xgboost import XGBRegressor
import joblib
import sys

BASE = Path(__file__).resolve().parents[2]
DATA_DIR = BASE / "data" / "processed"
MODEL_DIR = BASE / "ml" / "models"
REPORT_DIR = BASE / "docs"

NUMERIC = [
    "temperature_c", "humidity_pct", "light_lux", "co2_ppm",
    "temp_change_rate", "temp_moving_avg", "max_temp_exposure",
    "time_outside_safe_range_minutes", "cumulative_thermal_exposure",
    "humidity_change_rate", "delivery_delay_hours", "distance_remaining_km",
]
CATEGORICAL = ["fruit_type"]
TARGET = "spoilage_risk_reference"

def build_pipeline(model):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", model)])

def run_one(name, model, X_trainval, y_trainval, X_test, y_test, y_test_label, kfold):
    pipe = build_pipeline(model)
    cv_scores = cross_validate(
        pipe, X_trainval, y_trainval, cv=kfold,
        scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
        n_jobs=2,
    )
    cv_rmse = -cv_scores["test_rmse"].mean()
    cv_rmse_std = cv_scores["test_rmse"].std()
    cv_r2 = cv_scores["test_r2"].mean()

    pipe.fit(X_trainval, y_trainval)
    y_pred = pipe.predict(X_test)
    y_pred_clip = np.clip(y_pred, 0, 1)
    y_pred_label = (y_pred_clip >= 0.5).astype(int)

    result = {
        "cv_rmse_mean": round(cv_rmse, 4),
        "cv_rmse_std": round(cv_rmse_std, 4),
        "cv_r2_mean": round(cv_r2, 4),
        "test_rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
        "test_mae": round(mean_absolute_error(y_test, y_pred), 4),
        "test_r2": round(r2_score(y_test, y_pred), 4),
        "test_accuracy": round(accuracy_score(y_test_label, y_pred_label), 4),
        "test_f1": round(f1_score(y_test_label, y_pred_label), 4),
        "test_roc_auc": round(roc_auc_score(y_test_label, y_pred_clip), 4),
    }
    joblib.dump(pipe, MODEL_DIR / f"baseline_{name}.joblib")
    print(f"{name:20s} CV RMSE: {cv_rmse:.4f} (+/-{cv_rmse_std:.4f})  Test RMSE: {result['test_rmse']:.4f}  Test AUC: {result['test_roc_auc']:.4f}")
    return result

def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    trainval = pd.concat([train, val], ignore_index=True)

    X_trainval = trainval[NUMERIC + CATEGORICAL]
    y_trainval = trainval[TARGET]
    X_test = test[NUMERIC + CATEGORICAL]
    y_test = test[TARGET]
    y_test_label = test["spoilage_label"]
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    report_path = REPORT_DIR / "baseline_comparison.json"
    results = json.loads(report_path.read_text()) if report_path.exists() else {}

    if which in ("gb", "both"):
        results["gradient_boosting"] = run_one(
            "gradient_boosting",
            GradientBoostingRegressor(n_estimators=150, max_depth=4, random_state=42),
            X_trainval, y_trainval, X_test, y_test, y_test_label, kfold,
        )
        report_path.write_text(json.dumps(results, indent=2))

    if which in ("xgb", "both"):
        results["xgboost"] = run_one(
            "xgboost",
            XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=2),
            X_trainval, y_trainval, X_test, y_test, y_test_label, kfold,
        )
        report_path.write_text(json.dumps(results, indent=2))

    print(f"\nSaved -> {report_path}")

if __name__ == "__main__":
    main()
