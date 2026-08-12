# Data Dictionary — Cold-Chain Spoilage Prediction Dataset

## Source
Real ground-truth data: **"A Multi-Parameter Dataset for Machine Learning Based Fruit
Spoilage Prediction in an IoT-Enabled Cold Storage System"** (Mendeley Data,
`czz68d9fwj`), 10,996 lab-measured readings across 4 produce types.

## Pipeline
1. `01_clean_data.py` — fixes column-name typos, merges the `Bad`/`BAD` label
   casing bug, drops 2,880 exact duplicate rows → `fruit_spoilage_clean.csv`
   (8,115 real rows).
2. `02_train_reference_classifier.py` — trains a Logistic Regression on the
   real cleaned data (91% accuracy, 0.956 ROC-AUC on held-out real test set).
   This is the **reference labeling function**.
3. `03_generate_trajectories.py` — simulates 800 shipments × 60 timesteps
   (10-min intervals, 10-hour shipments): 70% stable, 30% degrading
   (simulated cooling-failure drift starting at a random point). Every
   timestep's `spoilage_label` is produced by the real reference classifier
   applied to that timestep's readings — not an arbitrary threshold rule.
   64 shipments (8%) get an injected sensor fault (stuck reading or
   impossible spike) for the anomaly detector to learn from.
4. `04_feature_engineering.py` — derives the feature set below and performs
   a **chronological split by `shipment_id`** (creation order): 560 train /
   120 val / 120 test shipments. No shipment's timesteps cross a split.

## Columns — `shipment_trajectories_engineered.csv` (and train/val/test.csv)

| Column | Type | Description |
|---|---|---|
| `shipment_id` | int | Unique shipment identifier; also the chronological ordering key for the train/val/test split |
| `timestep` | int | Step index within the shipment, 0-59 |
| `minutes_elapsed` | int | `timestep * 10`; minutes since shipment start |
| `fruit_type` | str | Orange / Pineapple / Banana / Tomato |
| `temperature_c` | float | Simulated sensor reading, °C |
| `humidity_pct` | float | Simulated sensor reading, % relative humidity |
| `light_lux` | float | Simulated sensor reading, lux |
| `co2_ppm` | float | Simulated sensor reading, ppm |
| `is_degrading_trajectory` | bool | Ground-truth simulation flag: was this shipment scripted to degrade (cooling failure) at some point |
| `is_sensor_fault` | bool | Ground-truth simulation flag: was this specific reading an injected sensor fault (stuck/impossible value) |
| `spoilage_risk_reference` | float | Probability of "Bad" from the real reference classifier (Logistic Regression), 0-1 |
| `spoilage_label` | int | Binary label (0=Good, 1=Bad) from the reference classifier — the LSTM's training target |
| `temp_change_rate` | float | °C per hour, first difference of `temperature_c` |
| `temp_moving_avg` | float | 60-minute (6-step) rolling mean of `temperature_c` |
| `max_temp_exposure` | float | Running max of `temperature_c` up to this timestep |
| `time_outside_safe_range_minutes` | int | Cumulative minutes spent outside the fruit-specific safe temperature band (5th-95th percentile of real "Good" rows, per fruit) |
| `cumulative_thermal_exposure` | float | Cumulative °C-hours spent above the fruit-specific safe max temperature |
| `humidity_change_rate` | float | %/hour, first difference of `humidity_pct` |
| `distance_remaining_km` | float | Synthetic logistics context: linearly decreasing from a random total route distance (150-1800 km) to 0 |
| `delivery_delay_hours` | float | Synthetic logistics context: small base delay + extra delay accruing after a degrading shipment's failure point (models a stalled/slowed vehicle) |

## Known characteristics (for the Threats-to-Validity section later)
- Sensor readings for simulated shipments are procedurally generated (random-walk with
  drift), not real IoT streams — grounded in real per-fruit baselines, but not
  itself real time-series data.
- Only 4 produce types, matching the source dataset's scope.
- Sensor-fault injection is scripted (stuck value / impossible spike), a
  simplification of the many possible real fault modes.
- `distance_remaining_km` and `delivery_delay_hours` are synthetic logistics
  context, not derived from any real routing dataset.
