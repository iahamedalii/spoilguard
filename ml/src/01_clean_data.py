"""
Milestone 2, Step 1: Clean the raw Mendeley fruit spoilage dataset.

Raw file has known issues (verified by inspection, not assumed):
  - Column headers have typos: "Light (Fux)" -> lux, "CO2 (pmm)" -> ppm
  - Class label has inconsistent casing: "Bad" (4617 rows) vs "BAD" (711 rows)
    which are the same class and must be merged before any modeling.
"""
import pandas as pd
from pathlib import Path

RAW_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "fruit_spoilage_raw.csv"
OUT_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "fruit_spoilage_clean.csv"

def main():
    df = pd.read_csv(RAW_PATH)
    print(f"Loaded raw: {df.shape}")

    # Rename to the schema specified in the build prompt (Section 5, step 1)
    df = df.rename(columns={
        "Fruit": "fruit_type",
        "Temp": "temperature_c",
        "Humid (%)": "humidity_pct",
        "Light (Fux)": "light_lux",
        "CO2 (pmm)": "co2_ppm",
        "Class": "spoilage_label_raw",
    })

    # Normalize fruit_type casing/whitespace
    df["fruit_type"] = df["fruit_type"].str.strip().str.title()

    # Fix the Bad/BAD casing bug -> binary label
    df["spoilage_label_raw"] = df["spoilage_label_raw"].str.strip().str.upper()
    label_map = {"GOOD": 0, "BAD": 1}
    unmapped = set(df["spoilage_label_raw"].unique()) - set(label_map.keys())
    if unmapped:
        raise ValueError(f"Unexpected label values after normalization: {unmapped}")
    df["spoilage_label"] = df["spoilage_label_raw"].map(label_map)
    df = df.drop(columns=["spoilage_label_raw"])

    # Sanity-check ranges (cold storage: reject physically impossible values)
    assert df["humidity_pct"].between(0, 100).all(), "humidity out of range"
    assert (df["light_lux"] >= 0).all(), "negative lux"
    assert (df["co2_ppm"] >= 0).all(), "negative co2"

    # Drop exact duplicate rows if any
    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df)} exact duplicate rows")

    df = df.reset_index(drop=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    print(f"\nSaved clean data: {df.shape} -> {OUT_PATH}")
    print("\nClass balance (0=Good, 1=Bad):")
    print(df["spoilage_label"].value_counts())
    print("\nFruit type counts:")
    print(df["fruit_type"].value_counts())
    print("\nFinal columns:", list(df.columns))

if __name__ == "__main__":
    main()
