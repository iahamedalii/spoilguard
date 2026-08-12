"""
Milestone 2, Step 2: Train a Logistic Regression on the real lab data.
This becomes the reference labeling function used to label simulated
shipment trajectories in step 3 -- so every simulated label traces back
to a model fit on real measurements, not an arbitrary rule.
"""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

BASE = Path(__file__).resolve().parents[2]
DATA_PATH = BASE / "data" / "processed" / "fruit_spoilage_clean.csv"
MODEL_PATH = BASE / "ml" / "models" / "reference_classifier.joblib"

NUMERIC = ["temperature_c", "humidity_pct", "light_lux", "co2_ppm"]
CATEGORICAL = ["fruit_type"]

def main():
    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC + CATEGORICAL]
    y = df["spoilage_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])

    clf = Pipeline([
        ("pre", pre),
        ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    print("=== Reference Classifier (Logistic Regression) — real held-out test set ===")
    print(classification_report(y_test, y_pred, target_names=["Good", "Bad"]))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print("Confusion matrix [[TN,FP],[FN,TP]]:")
    print(confusion_matrix(y_test, y_pred))

    # coefficients, for sanity: does higher temp -> higher spoilage prob, as expected physically?
    feature_names = (
        NUMERIC
        + list(clf.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(CATEGORICAL))
    )
    coefs = clf.named_steps["logreg"].coef_[0]
    print("\nFeature coefficients (positive = pushes toward 'Bad'):")
    for name, c in sorted(zip(feature_names, coefs), key=lambda x: -abs(x[1])):
        print(f"  {name:20s} {c:+.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"\nSaved reference classifier -> {MODEL_PATH}")

if __name__ == "__main__":
    main()
