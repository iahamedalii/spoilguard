"""
Milestone 4, Part A: Baseline models with k-fold cross-validation.

Baselines predict spoilage_risk_reference (continuous, 0-1) from the
engineered feature row directly -- these features (moving avg, cumulative
thermal exposure, etc.) already encode recent history, so a non-sequential
model is a fair baseline against the LSTM.

5-fold CV is used here (row-level) because, unlike the LSTM, these models
don't need chronological ordering -- each row's engineered features are
already a self-contained summary at that point in time.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, f1_score, roc_auc_score
from xgboost import XGBRegressor
import joblib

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

MODELS = {
    "linear_regression": LinearRegression(),
    "random_forest": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
    "gradient_boosting": GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42),
    "xgboost": XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=-1),
}


def build_pipeline(model):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    # For baseline CV we combine train+val (row-level, no shipment leakage
    # concern here since these models are not sequential) and hold test out
    trainval = pd.concat([train, val], ignore_index=True)

    X_trainval = trainval[NUMERIC + CATEGORICAL]
    y_trainval = trainval[TARGET]
    X_test = test[NUMERIC + CATEGORICAL]
    y_test = test[TARGET]
    y_test_label = test["spoilage_label"]

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, model in MODELS.items():
        pipe = build_pipeline(model)

        cv_scores = cross_validate(
            pipe, X_trainval, y_trainval, cv=kfold,
            scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
            n_jobs=-1,
        )
        cv_rmse = -cv_scores["test_rmse"].mean()
        cv_rmse_std = cv_scores["test_rmse"].std()
        cv_r2 = cv_scores["test_r2"].mean()

        # Fit on full train+val, evaluate on held-out test
        pipe.fit(X_trainval, y_trainval)
        y_pred = pipe.predict(X_test)
        y_pred_clip = np.clip(y_pred, 0, 1)
        y_pred_label = (y_pred_clip >= 0.5).astype(int)

        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        test_mae = mean_absolute_error(y_test, y_pred)
        test_r2 = r2_score(y_test, y_pred)
        test_acc = accuracy_score(y_test_label, y_pred_label)
        test_f1 = f1_score(y_test_label, y_pred_label)
        test_auc = roc_auc_score(y_test_label, y_pred_clip)

        results[name] = {
            "cv_rmse_mean": round(cv_rmse, 4),
            "cv_rmse_std": round(cv_rmse_std, 4),
            "cv_r2_mean": round(cv_r2, 4),
            "test_rmse": round(test_rmse, 4),
            "test_mae": round(test_mae, 4),
            "test_r2": round(test_r2, 4),
            "test_accuracy": round(test_acc, 4),
            "test_f1": round(test_f1, 4),
            "test_roc_auc": round(test_auc, 4),
        }

        joblib.dump(pipe, MODEL_DIR / f"baseline_{name}.joblib")
        print(f"{name:20s} CV RMSE: {cv_rmse:.4f} (+/-{cv_rmse_std:.4f})  Test RMSE: {test_rmse:.4f}  Test AUC: {test_auc:.4f}")

    report_path = REPORT_DIR / "baseline_comparison.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved baseline comparison -> {report_path}")

    # Markdown table for the write-up
    md_lines = [
        "# Baseline Model Comparison (Milestone 4)\n",
        "5-fold CV on train+val, final evaluation on held-out chronological test set.\n",
        "| Model | CV RMSE | CV R2 | Test RMSE | Test MAE | Test R2 | Test Acc | Test F1 | Test ROC-AUC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        md_lines.append(
            f"| {name} | {r['cv_rmse_mean']:.4f} ± {r['cv_rmse_std']:.4f} | {r['cv_r2_mean']:.4f} | "
            f"{r['test_rmse']:.4f} | {r['test_mae']:.4f} | {r['test_r2']:.4f} | "
            f"{r['test_accuracy']:.4f} | {r['test_f1']:.4f} | {r['test_roc_auc']:.4f} |"
        )
    (REPORT_DIR / "baseline_comparison.md").write_text("\n".join(md_lines))
    print(f"Saved markdown report -> {REPORT_DIR / 'baseline_comparison.md'}")

if __name__ == "__main__":
    main()
