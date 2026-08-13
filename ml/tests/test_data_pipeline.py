"""ML pipeline tests (Milestone 12): data integrity checks on the real
processed datasets, and model-artifact sanity checks."""
import sys
from pathlib import Path
BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "ml" / "src"))

import pandas as pd
import numpy as np
import joblib
import pytest

DATA_DIR = BASE / "data" / "processed"
MODEL_DIR = BASE / "ml" / "models"


class TestCleanedData:
    @pytest.fixture(scope="class")
    def clean_df(self):
        return pd.read_csv(DATA_DIR / "fruit_spoilage_clean.csv")

    def test_no_missing_values(self, clean_df):
        assert clean_df.isnull().sum().sum() == 0

    def test_labels_are_binary(self, clean_df):
        assert set(clean_df["spoilage_label"].unique()) <= {0, 1}

    def test_no_duplicate_class_casing(self, clean_df):
        """Regression test for the Bad/BAD casing bug found in Milestone 2."""
        assert clean_df["spoilage_label"].dtype in (int, np.int64)

    def test_humidity_in_valid_range(self, clean_df):
        assert clean_df["humidity_pct"].between(0, 100).all()

    def test_four_fruit_types(self, clean_df):
        assert set(clean_df["fruit_type"].unique()) == {"Orange", "Pineapple", "Banana", "Tomato"}


class TestEngineeredData:
    @pytest.fixture(scope="class")
    def engineered_df(self):
        return pd.read_csv(DATA_DIR / "shipment_trajectories_engineered.csv")

    def test_no_shipment_crosses_split(self):
        train = set(pd.read_csv(DATA_DIR / "train.csv")["shipment_id"])
        val = set(pd.read_csv(DATA_DIR / "val.csv")["shipment_id"])
        test = set(pd.read_csv(DATA_DIR / "test.csv")["shipment_id"])
        assert train & val == set()
        assert train & test == set()
        assert val & test == set()

    def test_all_required_features_present(self, engineered_df):
        required = [
            "temp_change_rate", "temp_moving_avg", "max_temp_exposure",
            "time_outside_safe_range_minutes", "cumulative_thermal_exposure",
            "humidity_change_rate", "delivery_delay_hours", "distance_remaining_km",
        ]
        for col in required:
            assert col in engineered_df.columns

    def test_each_shipment_has_60_timesteps(self, engineered_df):
        counts = engineered_df.groupby("shipment_id").size()
        assert (counts == 60).all()


class TestModelArtifacts:
    def test_reference_classifier_loads_and_predicts(self):
        clf = joblib.load(MODEL_DIR / "reference_classifier.joblib")
        X = pd.DataFrame([{"temperature_c": 23, "humidity_pct": 90, "light_lux": 12, "co2_ppm": 360, "fruit_type": "Orange"}])
        proba = clf.predict_proba(X)
        assert proba.shape == (1, 2)
        assert 0 <= proba[0][1] <= 1

    def test_anomaly_detector_loads(self):
        iso = joblib.load(MODEL_DIR / "sensor_anomaly_isoforest.joblib")
        pred = iso.predict([[0.1, 0.1]])
        assert pred[0] in (-1, 1)

    def test_lstm_scaler_and_feature_columns_consistent(self):
        scaler = joblib.load(MODEL_DIR / "lstm_feature_scaler.joblib")
        feature_cols = joblib.load(MODEL_DIR / "lstm_feature_columns.joblib")
        assert scaler.n_features_in_ == 12  # NUMERIC feature count
        assert len(feature_cols) == 16  # 12 numeric + 4 one-hot fruit
