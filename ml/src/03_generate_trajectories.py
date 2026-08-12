"""
Milestone 2, Step 3-5: Generate simulated shipment trajectories.

- 800 shipments, 60 timesteps @ 10-min intervals (=10 hours per shipment)
- 70% stable (fluctuate near safe baseline), 30% degrading (drift toward
  unsafe conditions, simulating e.g. a cooling failure or door left open)
- Each timestep's environmental reading is labeled via the REAL reference
  classifier trained in step 2 (predict_proba), not an arbitrary rule
- A small fraction of trajectories get injected sensor faults: stuck
  values (sensor frozen) and impossible spikes (sensor malfunction)
"""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
CLEAN_PATH = BASE / "data" / "processed" / "fruit_spoilage_clean.csv"
MODEL_PATH = BASE / "ml" / "models" / "reference_classifier.joblib"
OUT_PATH = BASE / "data" / "processed" / "shipment_trajectories_raw.csv"

RNG = np.random.default_rng(42)

N_SHIPMENTS = 800
N_TIMESTEPS = 60          # 10-hour shipment at 10-min intervals
INTERVAL_MIN = 10
STABLE_FRACTION = 0.70
FAULT_FRACTION = 0.08     # fraction of shipments that get an injected sensor fault
FRUITS = ["Orange", "Pineapple", "Banana", "Tomato"]

# Safe baseline ranges per fruit, derived from the real cleaned data's
# "Good" rows (so simulated stable shipments start in a realistic regime)
def safe_baselines(df):
    good = df[df["spoilage_label"] == 0]
    baselines = {}
    for fruit in FRUITS:
        sub = good[good["fruit_type"] == fruit]
        if len(sub) < 5:
            sub = good  # fallback if a fruit has too few "Good" rows
        baselines[fruit] = {
            "temperature_c": (sub["temperature_c"].mean(), sub["temperature_c"].std() or 0.5),
            "humidity_pct": (sub["humidity_pct"].mean(), sub["humidity_pct"].std() or 2.0),
            "light_lux": (sub["light_lux"].mean(), sub["light_lux"].std() or 5.0),
            "co2_ppm": (sub["co2_ppm"].mean(), sub["co2_ppm"].std() or 20.0),
        }
    return baselines


def simulate_shipment(shipment_id, fruit, is_degrading, baselines, inject_fault):
    b = baselines[fruit]
    temp0 = RNG.normal(b["temperature_c"][0], b["temperature_c"][1] * 0.5)
    hum0 = RNG.normal(b["humidity_pct"][0], b["humidity_pct"][1] * 0.5)
    light0 = max(0, RNG.normal(b["light_lux"][0], b["light_lux"][1] * 0.5))
    co20 = max(0, RNG.normal(b["co2_ppm"][0], b["co2_ppm"][1] * 0.5))

    temps, hums, lights, co2s = [], [], [], []
    t, h, l, c = temp0, hum0, light0, co20

    if is_degrading:
        # drift starts at a random point in the shipment (simulating an
        # equipment failure partway through transit), then accelerates
        fail_start = RNG.integers(10, 35)
        temp_drift_rate = RNG.uniform(0.15, 0.45)   # deg C per step after failure
        hum_drift_rate = RNG.uniform(0.3, 0.8)
        light_drift_rate = RNG.uniform(1.0, 3.0)
        co2_drift_rate = RNG.uniform(3.0, 8.0)
    for step in range(N_TIMESTEPS):
        noise_t = RNG.normal(0, 0.15)
        noise_h = RNG.normal(0, 0.5)
        noise_l = RNG.normal(0, 1.5)
        noise_c = RNG.normal(0, 4.0)

        if is_degrading and step >= fail_start:
            t += temp_drift_rate + noise_t
            h += hum_drift_rate + noise_h
            l += light_drift_rate + noise_l
            c += co2_drift_rate + noise_c
        else:
            # mean-reverting noise around baseline (stable behavior)
            t += 0.2 * (temp0 - t) + noise_t
            h += 0.2 * (hum0 - h) + noise_h
            l += 0.2 * (light0 - l) + noise_l
            c += 0.2 * (co20 - c) + noise_c

        temps.append(t)
        hums.append(max(0, min(100, h)))
        lights.append(max(0, l))
        co2s.append(max(0, c))

    df = pd.DataFrame({
        "shipment_id": shipment_id,
        "timestep": np.arange(N_TIMESTEPS),
        "minutes_elapsed": np.arange(N_TIMESTEPS) * INTERVAL_MIN,
        "fruit_type": fruit,
        "temperature_c": temps,
        "humidity_pct": hums,
        "light_lux": lights,
        "co2_ppm": co2s,
        "is_degrading_trajectory": is_degrading,
        "is_sensor_fault": False,
    })

    if inject_fault:
        fault_type = RNG.choice(["stuck", "spike"])
        fault_len = RNG.integers(3, 8)
        fault_start = RNG.integers(0, N_TIMESTEPS - fault_len)
        idx = slice(fault_start, fault_start + fault_len)
        if fault_type == "stuck":
            # sensor freezes at its last real value for several readings
            stuck_val = df.loc[fault_start, "temperature_c"]
            df.loc[idx, "temperature_c"] = stuck_val
        else:
            # impossible spike (sensor malfunction, not real conditions)
            df.loc[idx, "temperature_c"] = RNG.choice([-40.0, 90.0])
            df.loc[idx, "humidity_pct"] = RNG.choice([-10.0, 150.0])
        df.loc[idx, "is_sensor_fault"] = True

    return df


def main():
    clean = pd.read_csv(CLEAN_PATH)
    baselines = safe_baselines(clean)
    ref_clf = joblib.load(MODEL_PATH)

    n_stable = int(N_SHIPMENTS * STABLE_FRACTION)
    n_degrading = N_SHIPMENTS - n_stable
    n_faulted = int(N_SHIPMENTS * FAULT_FRACTION)

    fault_shipment_ids = set(RNG.choice(N_SHIPMENTS, size=n_faulted, replace=False))

    all_dfs = []
    shipment_types = [False] * n_stable + [True] * n_degrading
    RNG.shuffle(shipment_types)

    for sid in range(N_SHIPMENTS):
        fruit = RNG.choice(FRUITS)
        is_degrading = shipment_types[sid]
        inject_fault = sid in fault_shipment_ids
        traj = simulate_shipment(sid, fruit, is_degrading, baselines, inject_fault)
        all_dfs.append(traj)

    full = pd.concat(all_dfs, ignore_index=True)

    # Label every timestep with the REAL reference classifier -- this is
    # what makes the label grounded rather than an arbitrary threshold rule.
    # For fault-flagged rows, we still compute it (for comparison) but the
    # anomaly detector (Milestone 6) will be the one that flags/excludes them.
    X = full[["temperature_c", "humidity_pct", "light_lux", "co2_ppm", "fruit_type"]]
    full["spoilage_risk_reference"] = ref_clf.predict_proba(X)[:, 1]
    full["spoilage_label"] = ref_clf.predict(X)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUT_PATH, index=False)

    print(f"Generated {N_SHIPMENTS} shipments x {N_TIMESTEPS} timesteps = {len(full)} rows")
    print(f"  stable: {n_stable}, degrading: {n_degrading}, with injected sensor fault: {n_faulted}")
    print(f"Saved -> {OUT_PATH}")
    print("\nSpoilage label distribution (reference-classifier-derived):")
    print(full["spoilage_label"].value_counts())
    print("\nSensor fault rows:", full["is_sensor_fault"].sum())
    print("\nSample degrading shipment (last 5 rows of a degrading shipment):")
    deg_id = full[full["is_degrading_trajectory"]]["shipment_id"].iloc[0]
    print(full[full["shipment_id"] == deg_id].tail(5)[
        ["timestep", "temperature_c", "humidity_pct", "spoilage_risk_reference", "spoilage_label"]
    ])

if __name__ == "__main__":
    main()
