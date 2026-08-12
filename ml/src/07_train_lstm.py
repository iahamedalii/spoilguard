"""
Milestone 4, Part B (training): LSTM for spoilage risk.

Dropout layers are included now (not added later) so that Milestone 5 can
enable MC Dropout at inference time on this exact trained model, without
retraining -- the model is architected for uncertainty estimation from the
start, per the build spec's "no breaking renames mid-build" principle.

Chronological split (no shuffling across shipments) is used, as required --
this is NOT k-fold CV, unlike the baselines.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, f1_score, roc_auc_score
import json

tf.random.set_seed(42)
np.random.seed(42)

BASE = Path(__file__).resolve().parents[2]
DATA_DIR = BASE / "data" / "processed"
MODEL_DIR = BASE / "ml" / "models"
REPORT_DIR = BASE / "docs"


def build_model(input_shape, dropout_rate=0.3):
    inputs = keras.Input(shape=input_shape)
    x = keras.layers.LSTM(64, return_sequences=True)(inputs)
    x = keras.layers.Dropout(dropout_rate)(x, training=None)
    x = keras.layers.LSTM(32)(x)
    x = keras.layers.Dropout(dropout_rate)(x, training=None)
    x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Dropout(dropout_rate)(x, training=None)
    outputs = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model


def main():
    data = np.load(DATA_DIR / "lstm_sequences.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test, ylab_test = data["X_test"], data["y_test"], data["ylab_test"]

    model = build_model(input_shape=X_train.shape[1:])
    model.summary()

    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=25,
        batch_size=128,
        callbacks=[early_stop],
        verbose=2,
    )

    model.save(MODEL_DIR / "lstm_spoilage_model.keras")

    y_pred = model.predict(X_test, verbose=0).flatten()
    y_pred_label = (y_pred >= 0.5).astype(int)

    result = {
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
        "test_mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
        "test_r2": round(float(r2_score(y_test, y_pred)), 4),
        "test_accuracy": round(float(accuracy_score(ylab_test, y_pred_label)), 4),
        "test_f1": round(float(f1_score(ylab_test, y_pred_label)), 4),
        "test_roc_auc": round(float(roc_auc_score(ylab_test, y_pred)), 4),
        "epochs_trained": len(history.history["loss"]),
        "final_val_loss": round(float(history.history["val_loss"][-1]), 5),
    }

    report_path = REPORT_DIR / "baseline_comparison.json"
    results = json.loads(report_path.read_text())
    results["lstm"] = result
    report_path.write_text(json.dumps(results, indent=2))

    print("\n=== LSTM Test Results ===")
    for k, v in result.items():
        print(f"  {k}: {v}")
    print(f"\nSaved model -> {MODEL_DIR / 'lstm_spoilage_model.keras'}")
    print(f"Updated -> {report_path}")

if __name__ == "__main__":
    main()
