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


_fast_cache = {}


def mc_dropout_predict_fast(model, X, n_passes=30):
    """Same estimate as mc_dropout_predict, but ONE batched call instead of n_passes separate calls.
    X has shape (1, window, features) (a single live request). The window is repeated n_passes times; with dropout
    active every copy gets its own random mask, so the result is the same Monte Carlo estimate.
    The compiled function is cached, so only the first call pays the tracing cost."""
    key = (id(model), n_passes)
    if key not in _fast_cache:
        @tf.function(reduce_retracing=True)
        def forward(x):
            return model(x, training=True)
        _fast_cache[key] = forward
    batch = tf.constant(np.repeat(X, n_passes, axis=0))
    preds = _fast_cache[key](batch).numpy().ravel()
    return np.array([preds.mean()]), np.array([preds.std()]), preds[None, :]