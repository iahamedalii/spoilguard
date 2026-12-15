"""
Experiment 2: Why is /api/predict slow, and how much does batching the MC Dropout passes help?

Current code (mc_dropout_predict) runs 30 separate forward passes of ONE window (batch size 1).
Batched version: repeat the window 30 times and run ONE forward call. With dropout active each copy
gets its own random mask, so this is the same Monte Carlo estimate with far less framework overhead.

Also checks that both versions give statistically equivalent mean / uncertainty.
Run on YOUR machine for the numbers you put in the paper:  python ml/src/14_batched_mc_latency.py
"""
import os, sys, time, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "ml" / "src"))
from mc_dropout import load_mc_model, mc_dropout_predict

DATA = BASE / "data" / "processed"
DOCS = BASE / "docs"
N_PASSES = 30
N_WINDOWS = 60           # single-window requests, like live API calls


def mc_predict_batched(model, x_window, n_passes=N_PASSES):
    """x_window: (1, 12, features). Tile n_passes copies and do one call."""
    tiled = np.repeat(x_window, n_passes, axis=0)
    preds = model(tiled, training=True).numpy().ravel()
    return float(preds.mean()), float(preds.std())


@tf.function(reduce_retracing=True)
def _fast_forward(model, x):
    return model(x, training=True)


def mc_predict_batched_graph(model, x_window, n_passes=N_PASSES):
    tiled = tf.constant(np.repeat(x_window, n_passes, axis=0))
    preds = _fast_forward(model, tiled).numpy().ravel()
    return float(preds.mean()), float(preds.std())


def timeit(fn, windows):
    times = []
    for w in windows:
        t = time.perf_counter()
        fn(w)
        times.append((time.perf_counter() - t) * 1000)
    times = np.array(times)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99))}


def main():
    d = np.load(DATA / "lstm_sequences.npz")
    X = d["X_test"]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), N_WINDOWS, replace=False)
    windows = [X[i:i + 1] for i in idx]
    model = load_mc_model()

    # warm-up so first-call graph building is not counted
    for _ in range(3):
        mc_dropout_predict(model, windows[0], N_PASSES)
        mc_predict_batched(model, windows[0])
        mc_predict_batched_graph(model, windows[0])

    results = {
        "current_30_sequential_calls": timeit(lambda w: mc_dropout_predict(model, w, N_PASSES), windows),
        "batched_one_call_eager": timeit(lambda w: mc_predict_batched(model, w), windows),
        "batched_one_call_tf_function": timeit(lambda w: mc_predict_batched_graph(model, w), windows),
    }

    # equivalence check on 200 windows
    mu_a, sd_a, mu_b, sd_b = [], [], [], []
    for w in windows:
        m, s, _ = mc_dropout_predict(model, w, N_PASSES)
        mu_a.append(float(m[0])); sd_a.append(float(s[0]))
        m2, s2 = mc_predict_batched(model, w)
        mu_b.append(m2); sd_b.append(s2)
    results["equivalence"] = {
        "mean_abs_diff_of_risk": float(np.mean(np.abs(np.array(mu_a) - np.array(mu_b)))),
        "mean_uncertainty_sequential": float(np.mean(sd_a)),
        "mean_uncertainty_batched": float(np.mean(sd_b)),
    }

    base = results["current_30_sequential_calls"]["median_ms"]
    for k, v in results.items():
        if k != "equivalence":
            v["speedup_vs_current"] = base / v["median_ms"]
    print(json.dumps(results, indent=2))
    (DOCS / "batched_mc_latency_results.json").write_text(json.dumps(results, indent=2))
    print("\nNOTE: absolute times depend on this machine's CPU; the paper should report the numbers from YOUR machine.")


if __name__ == "__main__":
    main()
