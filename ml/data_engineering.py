"""
data_engineering.py

Turns the raw Kaggle daily-weather CSV (india_2000_2024_daily_weather.csv) into
a per-city, per-day feature table that ml_model.py can train on, and that
run_predictions.py mirrors at inference time.

Input columns (raw CSV):
    city, date, temperature_2m_max, temperature_2m_min,
    apparent_temperature_max, apparent_temperature_min,
    precipitation_sum, rain_sum, weather_code,
    wind_speed_10m_max, wind_gusts_10m_max, wind_direction_10m_dominant

What this script does:
    1. Maps the raw WMO `weather_code` (0,1,2,3,51,53,55,61,63,65) down to the
       5-class scheme app.py / run_predictions.py expect:
           0 = Clear / Partly Cloudy
           1 = Overcast
           2 = Light Drizzle
           3 = Rain
           4 = Other
    2. Engineers `month` and `temp_range` (max - min).
       NOTE: no humidity_index is created -- the raw CSV has no humidity
       column, and per project decision we do not train on a proxy. Live
       humidity is used only at inference time (OpenWeather), for the
       narrative report, never as a model feature.
    3. Builds the supervised targets by shifting *within each city* so we
       never leak one city's "tomorrow" across another city's rows:
           target_weather_class = next day's mapped class for that city
           target_temp_max      = next day's temperature_2m_max for that city
    4. Drops the final (label-less) day per city and writes the result to
       ml/data/processed_features.csv.

Run:
    python data_engineering.py
"""

import os
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_CSV = os.path.join(SCRIPT_DIR, "data", "india_2000_2024_daily_weather.csv")
OUT_CSV = os.path.join(SCRIPT_DIR, "data", "processed_features.csv")

# --- WMO weather_code -> 5-class scheme used by app.py / run_predictions.py ---
# 0,1   -> Clear / Partly Cloudy
# 2,3   -> Overcast
# 51,53,55 -> Light Drizzle
# 61,63,65 -> Rain
# anything else -> Other
WMO_TO_CLASS = {
    0: 0, 1: 0,
    2: 1, 3: 1,
    51: 2, 53: 2, 55: 2,
    61: 3, 63: 3, 65: 3,
}

CLASS_LABELS = {
    0: "Clear / Partly Cloudy",
    1: "Overcast",
    2: "Light Drizzle",
    3: "Rain",
    4: "Other",
}

# Features used by BOTH models. Kept identical to what run_predictions.py
# assembles at inference time, and to what app.py's STATIC bundles expect.
CLASSIFIER_FEATURES = [
    "temperature_2m_max", "temperature_2m_min", "temp_range",
    "wind_speed_10m_max", "precipitation_sum", "month",
]
REGRESSOR_FEATURES = [
    "temperature_2m_max", "temperature_2m_min", "precipitation_sum",
    "wind_speed_10m_max", "month", "temp_range",
]


def map_weather_code(code: int) -> int:
    return WMO_TO_CLASS.get(int(code), 4)  # 4 = "Other" for anything unmapped


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["city", "date"]).reset_index(drop=True)

    df["month"] = df["date"].dt.month
    df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]
    df["weather_class"] = df["weather_code"].apply(map_weather_code)
    df["weather_label"] = df["weather_class"].map(CLASS_LABELS)

    return df


def build_supervised_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Shift within each city group so day N's features predict day N+1's
    weather_class and temperature_2m_max. Drops the last day per city
    (no "tomorrow" to label it with)."""
    df = df.copy()
    df["target_weather_class"] = df.groupby("city")["weather_class"].shift(-1)
    df["target_temp_max"] = df.groupby("city")["temperature_2m_max"].shift(-1)
    df = df.dropna(subset=["target_weather_class", "target_temp_max"]).reset_index(drop=True)
    df["target_weather_class"] = df["target_weather_class"].astype(int)
    return df


def main():
    if not os.path.exists(RAW_CSV):
        raise FileNotFoundError(
            f"Raw dataset not found at {RAW_CSV}. "
            "Place india_2000_2024_daily_weather.csv in ml/data/."
        )

    print(f"Loading raw dataset: {RAW_CSV}")
    raw = pd.read_csv(RAW_CSV)
    print(f"  {len(raw)} rows, {raw['city'].nunique()} cities")

    print("Engineering features (month, temp_range, 5-class weather label)...")
    featured = engineer_features(raw)

    print("Building next-day supervised targets (per-city shift, no cross-city leakage)...")
    supervised = build_supervised_targets(featured)
    print(f"  {len(supervised)} labeled rows after dropping each city's final day")

    keep_cols = [
        "city", "date",
        "temperature_2m_max", "temperature_2m_min",
        "apparent_temperature_max", "apparent_temperature_min",
        "precipitation_sum", "rain_sum",
        "wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant",
        "month", "temp_range",
        "weather_code", "weather_class", "weather_label",
        "target_weather_class", "target_temp_max",
    ]
    supervised = supervised[keep_cols]

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    supervised.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV}")
    print("\nClass balance (target_weather_class):")
    print(supervised["target_weather_class"].value_counts().sort_index().rename(CLASS_LABELS))


if __name__ == "__main__":
    main()
