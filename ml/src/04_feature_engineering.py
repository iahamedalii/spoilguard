"""
Milestone 2, Step 4 & 6: Feature engineering + chronological split.

Derived features (Section 5, step 4 of the build spec):
  temp_change_rate, temp_moving_avg, max_temp_exposure,
  time_outside_safe_range_minutes, cumulative_thermal_exposure,
  humidity_change_rate, delivery_delay_hours, distance_remaining_km

Safe range is derived from the REAL cleaned data's "Good" rows (not an
arbitrary guess), per fruit type.

Split: chronological by shipment_id (shipment_id order = creation order
in the simulator) -> first 70% of shipments = train, next 15% = val,
last 15% = test. No shipment's timesteps are split across sets.
"""
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
CLEAN_PATH = BASE / "data" / "processed" / "fruit_spoilage_clean.csv"
TRAJ_PATH = BASE / "data" / "processed" / "shipment_trajectories_raw.csv"
OUT_DIR = BASE / "data" / "processed"

RNG = np.random.default_rng(7)
MOVING_AVG_WINDOW = 6          # 60 minutes (6 steps @ 10 min)
INTERVAL_HOURS = 10 / 60

def safe_temp_ranges(clean_df):
    good = clean_df[clean_df["spoilage_label"] == 0]
    ranges = {}
    for fruit, sub in good.groupby("fruit_type"):
        lo, hi = sub["temperature_c"].quantile([0.05, 0.95])
        ranges[fruit] = (lo, hi)
    return ranges


def engineer_shipment(df, safe_ranges):
    df = df.sort_values("timestep").reset_index(drop=True)
    fruit = df["fruit_type"].iloc[0]
    lo, hi = safe_ranges.get(fruit, (df["temperature_c"].quantile(0.05), df["temperature_c"].quantile(0.95)))

    df["temp_change_rate"] = df["temperature_c"].diff().fillna(0) / (10 / 60)  # deg C per hour
    df["temp_moving_avg"] = df["temperature_c"].rolling(MOVING_AVG_WINDOW, min_periods=1).mean()
    df["max_temp_exposure"] = df["temperature_c"].cummax()

    outside = (df["temperature_c"] < lo) | (df["temperature_c"] > hi)
    df["time_outside_safe_range_minutes"] = (outside.astype(int) * 10).cumsum()

    excess = (df["temperature_c"] - hi).clip(lower=0)
    df["cumulative_thermal_exposure"] = (excess * (10 / 60)).cumsum()  # degC-hours above safe max

    df["humidity_change_rate"] = df["humidity_pct"].diff().fillna(0) / (10 / 60)

    # Synthetic logistics context per shipment (not derived from sensors)
    total_distance = df.attrs["total_distance_km"]
    n = len(df)
    df["distance_remaining_km"] = np.linspace(total_distance, 0, n)

    # Delay accrues after the shipment starts degrading (simulating that a
    # cooling failure also slows the vehicle down), else stays near zero.
    base_delay = df.attrs["base_delay_hours"]
    degrading_mask = df["is_degrading_trajectory"].astype(bool)
    if degrading_mask.any():
        fail_idx = df.index[degrading_mask].min() if degrading_mask.any() else n
    extra_delay = np.where(
        df["timestep"] >= (df["timestep"].where(degrading_mask).min() if degrading_mask.any() else n + 1),
        (df["timestep"] - (df["timestep"].where(degrading_mask).min() if degrading_mask.any() else 0)).clip(lower=0) * 0.03,
        0.0,
    )
    df["delivery_delay_hours"] = base_delay + extra_delay

    return df


def main():
    clean = pd.read_csv(CLEAN_PATH)
    traj = pd.read_csv(TRAJ_PATH)
    safe_ranges = safe_temp_ranges(clean)
    print("Safe temperature ranges (5th-95th pct of real 'Good' rows), per fruit:")
    for f, (lo, hi) in safe_ranges.items():
        print(f"  {f:12s} [{lo:.1f}, {hi:.1f}] C")

    engineered = []
    for sid, g in traj.groupby("shipment_id"):
        g = g.copy()
        g.attrs["total_distance_km"] = RNG.uniform(150, 1800)
        g.attrs["base_delay_hours"] = RNG.uniform(0, 0.5)
        engineered.append(engineer_shipment(g, safe_ranges))

    full = pd.concat(engineered, ignore_index=True)

    # Chronological split by shipment_id (shipment_id represents creation order)
    ids = sorted(full["shipment_id"].unique())
    n = len(ids)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    train_ids = set(ids[:n_train])
    val_ids = set(ids[n_train:n_train + n_val])
    test_ids = set(ids[n_train + n_val:])

    train_df = full[full["shipment_id"].isin(train_ids)].reset_index(drop=True)
    val_df = full[full["shipment_id"].isin(val_ids)].reset_index(drop=True)
    test_df = full[full["shipment_id"].isin(test_ids)].reset_index(drop=True)

    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)
    full.to_csv(OUT_DIR / "shipment_trajectories_engineered.csv", index=False)

    print(f"\nShipments -> train: {len(train_ids)}, val: {len(val_ids)}, test: {len(test_ids)}")
    print(f"Rows      -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")
    print("\nFinal engineered columns:")
    print(list(full.columns))
    print("\nSample row:")
    print(full.iloc[100])

if __name__ == "__main__":
    main()
