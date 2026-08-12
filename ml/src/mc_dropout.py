"""
Milestone 5, Part A: MC Dropout inference.

Standard Keras inference disables Dropout. Here we force dropout layers to
stay ACTIVE at inference time and run N stochastic forward passes on the
same input -- the spread across those N passes is the uncertainty estimate
(Monte Carlo Dropout, Gal & Ghahramani 2016), not a separate model.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE / "ml" / "models"


def load_mc_model():
    """Load the trained LSTM and return a callable that runs with dropout
    forced ON, regardless of Keras' default training=False at inference."""
    model = keras.models.load_model(MODEL_DIR / "lstm_spoilage_model.keras")
    return model


def mc_dropout_predict(model, X, n_passes=30):
    """
    Run N stochastic forward passes with dropout active.
    Returns (mean_risk, std_uncertainty) per sample.
    X: shape (batch, window, features)
    """
    preds = np.stack([
        model(X, training=True).numpy().flatten()
        for _ in range(n_passes)
    ], axis=0)  # (n_passes, batch)
    mean_risk = preds.mean(axis=0)
    uncertainty = preds.std(axis=0)
    return mean_risk, uncertainty, preds


def classify_confidence(uncertainty, low_thresh, high_thresh):
    """LOW uncertainty -> HIGH confidence, etc. Thresholds are data-derived
    (33rd/67th percentile of uncertainty on the validation set) -- see
    08_calibration_ablation.py for how they're computed, not hardcoded guesses."""
    levels = np.full(uncertainty.shape, "MEDIUM", dtype=object)
    levels[uncertainty <= low_thresh] = "HIGH"
    levels[uncertainty >= high_thresh] = "LOW"
    return levels
