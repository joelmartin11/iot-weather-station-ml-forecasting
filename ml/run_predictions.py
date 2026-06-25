"""
run_predictions.py

The inference engine. This is the single source of truth for "make a
forecast" -- app.py's /run_prediction Flask route imports and calls
run_predictions() directly instead of re-implementing this logic, so there
is exactly one place this code lives.

Data sources blended into one feature row:
    1. data/sensor_data.csv  (written by ingest/data_receiver.py from the ESP32)
       -> Today's rows are averaged into a single daily reading. ONLY
          humidity, wind_speed and rain_mm are taken from the ESP32 here.
          The ESP32 also reports `temperature`, but per project decision
          that field is ALWAYS ignored in favor of OpenWeather, even though
          the ESP32 value is the physically-measured quantity for this
          device -- OpenWeather is the canonical temperature source for
          both training-time columns (temperature_2m_max/min) and the
          report narrative.
    2. OpenWeather "current weather" API (api.openweathermap.org)
       -> Fills temperature_2m_max/min, apparent_temperature_max/min,
          wind_gusts_10m_max, precipitation_sum, and live humidity (used
          ONLY in the narrative -- the models were never trained on
          humidity, since the historical CSV has no humidity column).
    3. The two trained model bundles (ml/models/*.pkl).

Output:
    - A human-readable, "spoken like a reporter" weather summary (string),
      identical in spirit to the report-style text app.py's old
      execute_prediction() printed.
    - ml/data/today_features.csv -- the assembled single-row feature table,
      in the exact column shape app.py's /upload route expects for
      `processed_features`, so the two code paths (CLI / web button) stay
      consistent.

CLI usage:
    python run_predictions.py

Programmatic usage (this is what app.py calls):
    from run_predictions import run_predictions
    result = run_predictions()
    # result = {"success": bool, "report": str, "data": {...}}
"""

import os
import sys
from datetime import datetime, timedelta

import joblib
import requests
import numpy as np
import pandas as pd
from dotenv import load_dotenv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(SCRIPT_DIR, "..", ".env"))

# --- Paths ---
# This file lives in ml/. sensor_data.csv lives in the shared top-level
# data/ folder (written by ingest/data_receiver.py), not inside ml/ or web/.
SENSOR_CSV_PATH = os.getenv(
    "SENSOR_CSV_PATH",
    os.path.join(SCRIPT_DIR, "..", "data", "sensor_data.csv"),
)
CLASS_MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "weather_class_model.pkl")
REG_MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "temp_forecast_model.pkl")
TODAY_FEATURES_OUT = os.path.join(SCRIPT_DIR, "data", "today_features.csv")

# --- OpenWeather config ---
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
OPENWEATHER_CITY = os.getenv("OPENWEATHER_CITY", "Chennai")
OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"

CLASS_LABELS = {
    0: "Clear / Partly Cloudy \u2600\ufe0f",
    1: "Overcast \u2601\ufe0f",
    2: "Light Drizzle \U0001f326\ufe0f",
    3: "Rain \U0001f327\ufe0f",
    4: "Other \U0001f32b\ufe0f",
}


# --------------------------------------------------------------------------
# Step 1: average today's ESP32 readings (humidity / wind / rain only)
# --------------------------------------------------------------------------
def load_sensor_averages(sensor_csv_path: str) -> dict:
    """Reads data/sensor_data.csv, filters to today's rows, and averages
    the ESP32-measured fields we actually trust (humidity, wind_speed,
    rain_mm). temperature is intentionally NOT used -- see module docstring.
    Returns a dict with NaN-safe defaults if the file or today's rows are
    missing (e.g. ESP32 hasn't run yet today)."""
    defaults = {"esp32_humidity": np.nan, "esp32_wind_speed": np.nan, "esp32_rain_mm": np.nan}

    if not os.path.exists(sensor_csv_path):
        print(f"[WARN] {sensor_csv_path} not found -- no ESP32 readings available today.")
        return defaults

    df = pd.read_csv(sensor_csv_path, on_bad_lines="skip")
    if df.empty or "timestamp" not in df.columns:
        return defaults

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    today = datetime.now().date()
    todays = df[df["timestamp"].dt.date == today]

    if todays.empty:
        print(f"[WARN] No ESP32 rows for {today} in {sensor_csv_path}. Using OpenWeather only.")
        return defaults

    return {
        "esp32_humidity": pd.to_numeric(todays["humidity"], errors="coerce").mean(),
        "esp32_wind_speed": pd.to_numeric(todays["wind_speed"], errors="coerce").mean(),
        "esp32_rain_mm": pd.to_numeric(todays["rain_mm"], errors="coerce").mean(),
    }


# --------------------------------------------------------------------------
# Step 2: pull live OpenWeather data for the target city
# --------------------------------------------------------------------------
def fetch_openweather(city: str, api_key: str) -> dict:
    """Calls OpenWeather's current-weather endpoint. Returns a dict shaped
    to backfill the columns the models were trained on
    (temperature_2m_max/min, apparent_temperature_max/min,
    wind_gusts_10m_max, precipitation_sum) plus live humidity for the
    narrative. Falls back to clearly-marked placeholder values if the key
    is a dummy / the request fails, so the rest of the pipeline still runs
    end-to-end for demo purposes."""
    try:
        resp = requests.get(
            OPENWEATHER_URL,
            params={"q": city, "appid": api_key, "units": "metric"},
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()

        main = data.get("main", {})
        wind = data.get("wind", {})
        rain = data.get("rain", {})

        temp_max = main.get("temp_max", main.get("temp"))
        temp_min = main.get("temp_min", main.get("temp"))

        return {
            "temperature_2m_max": temp_max,
            "temperature_2m_min": temp_min,
            "apparent_temperature_max": main.get("feels_like"),
            "apparent_temperature_min": main.get("feels_like"),
            "wind_speed_10m_max": wind.get("speed"),
            "wind_gusts_10m_max": wind.get("gust", wind.get("speed")),
            "precipitation_sum": rain.get("1h", 0.0) or 0.0,
            "humidity_live": main.get("humidity"),
            "source": "openweather",
        }
    except Exception as e:
        print(f"[WARN] OpenWeather request failed ({e}). Using placeholder values "
              f"-- replace the dummy OPENWEATHER_API_KEY in .env with a real key.")
        return {
            "temperature_2m_max": 32.0,
            "temperature_2m_min": 24.0,
            "apparent_temperature_max": 34.0,
            "apparent_temperature_min": 25.0,
            "wind_speed_10m_max": 12.0,
            "wind_gusts_10m_max": 18.0,
            "precipitation_sum": 0.0,
            "humidity_live": 65.0,
            "source": "placeholder_fallback",
        }


# --------------------------------------------------------------------------
# Step 3: assemble the single feature row both models expect
# --------------------------------------------------------------------------
def build_feature_row(city: str, ow: dict) -> pd.DataFrame:
    today = datetime.now()
    temp_max = ow["temperature_2m_max"]
    temp_min = ow["temperature_2m_min"]

    row = {
        "city": city,
        "date": today.strftime("%Y-%m-%d"),
        "temperature_2m_max": temp_max,
        "temperature_2m_min": temp_min,
        "apparent_temperature_max": ow["apparent_temperature_max"],
        "apparent_temperature_min": ow["apparent_temperature_min"],
        "precipitation_sum": ow["precipitation_sum"],
        "wind_speed_10m_max": ow["wind_speed_10m_max"],
        "wind_gusts_10m_max": ow["wind_gusts_10m_max"],
        "month": today.month,
        "temp_range": (temp_max - temp_min) if temp_max is not None and temp_min is not None else np.nan,
    }
    return pd.DataFrame([row])


# --------------------------------------------------------------------------
# Step 4: run both models
# --------------------------------------------------------------------------
def predict(feature_row: pd.DataFrame, cls_bundle: dict, reg_bundle: dict) -> dict:
    cls_model, cls_scaler, cls_features = cls_bundle["model"], cls_bundle["scaler"], cls_bundle["features"]
    reg_model, reg_scaler, reg_features = reg_bundle["model"], reg_bundle["scaler"], reg_bundle["features"]

    X_cls = feature_row[cls_features]
    X_reg = feature_row[reg_features]

    X_cls_scaled = cls_scaler.transform(X_cls)
    X_reg_scaled = reg_scaler.transform(X_reg)

    if hasattr(cls_model, "predict_proba"):
        probs = cls_model.predict_proba(X_cls_scaled)[0]
        cls_label = int(np.argmax(probs))
    else:
        probs = None
        cls_label = int(cls_model.predict(X_cls_scaled)[0])

    pred_temp = float(reg_model.predict(X_reg_scaled)[0])

    return {
        "predicted_weather_code": cls_label,
        "predicted_weather_label": CLASS_LABELS.get(cls_label, f"code_{cls_label}"),
        "predicted_temp_max": round(pred_temp, 2),
        "probabilities": probs,
    }


# --------------------------------------------------------------------------
# Step 5: narrate the forecast like a reporter
# --------------------------------------------------------------------------
def build_report(city: str, feature_row: pd.DataFrame, ow: dict, sensor_avgs: dict, prediction: dict) -> str:
    row = feature_row.iloc[0]
    lines = []

    lines.append("=" * 50)
    lines.append(f"\U0001f324\ufe0f  Next-Day Weather Forecast -- {city}")
    lines.append("=" * 50)
    lines.append("")

    tomorrow = (datetime.now() + timedelta(days=1)).strftime("%A, %d %B %Y")
    lines.append(f"Good evening. Here's the outlook for {city} going into {tomorrow}.")
    lines.append("")

    label = prediction["predicted_weather_label"]
    temp = prediction["predicted_temp_max"]
    lines.append(
        f"Tomorrow is looking like {label}, with a forecast high near {temp:.1f}\u00b0C."
    )

    if ow.get("source") == "placeholder_fallback":
        lines.append(
            "(Note: live OpenWeather data was unavailable, so today's readings used "
            "fallback placeholder values -- set a real OPENWEATHER_API_KEY in .env "
            "for a live forecast.)"
        )

    humidity_live = ow.get("humidity_live")
    if humidity_live is not None and not (isinstance(humidity_live, float) and np.isnan(humidity_live)):
        if humidity_live > 80:
            lines.append(f"It's a humid one out there today -- currently sitting at {humidity_live:.0f}% humidity.")
        else:
            lines.append(f"Humidity is fairly comfortable today, around {humidity_live:.0f}%.")

    precip = row.get("precipitation_sum", 0.0) or 0.0
    if precip > 5.0:
        lines.append(f"There's been notable rainfall today, with {precip:.1f}mm recorded.")
    elif precip > 0.5:
        lines.append(f"A bit of light rain today -- about {precip:.1f}mm.")
    else:
        lines.append("No significant rainfall recorded today.")

    wind = row.get("wind_speed_10m_max")
    if wind is not None and not (isinstance(wind, float) and np.isnan(wind)):
        if wind > 20:
            lines.append(f"Winds have been brisk, peaking around {wind:.1f} km/h.")
        else:
            lines.append(f"Winds have stayed calm, around {wind:.1f} km/h.")

    lines.append("")
    lines.append("--- Today's Conditions (Source Breakdown) ---")
    lines.append(f"  Temp range (OpenWeather):      {row['temperature_2m_min']:.1f}\u00b0C to {row['temperature_2m_max']:.1f}\u00b0C")
    lines.append(f"  Humidity (OpenWeather, live):   {humidity_live if humidity_live is not None else 'n/a'}%")

    esp_h, esp_w, esp_r = sensor_avgs.get("esp32_humidity"), sensor_avgs.get("esp32_wind_speed"), sensor_avgs.get("esp32_rain_mm")
    if not (isinstance(esp_h, float) and np.isnan(esp_h)):
        lines.append(f"  ESP32 humidity (today's avg):   {esp_h:.1f}%")
    if not (isinstance(esp_w, float) and np.isnan(esp_w)):
        lines.append(f"  ESP32 wind speed (today's avg):  {esp_w:.1f} km/h")
    if not (isinstance(esp_r, float) and np.isnan(esp_r)):
        lines.append(f"  ESP32 rainfall (today's total avg): {esp_r:.2f} mm")
    lines.append("  (ESP32 temperature reading is recorded but not used -- OpenWeather is the model's temperature source.)")

    if prediction.get("probabilities") is not None:
        lines.append("")
        lines.append("--- Prediction Confidence ---")
        for i, p in enumerate(prediction["probabilities"]):
            lines.append(f"  {CLASS_LABELS.get(i, f'code_{i}'):<28} {p * 100:6.2f}%")

    lines.append("")
    lines.append("Prediction complete.")
    lines.append("=" * 50)

    return "\n".join(lines)


# --------------------------------------------------------------------------
# Entry point used by both the CLI and app.py
# --------------------------------------------------------------------------
def run_predictions(sensor_csv_path: str = None, city: str = None) -> dict:
    city = city or OPENWEATHER_CITY
    sensor_csv_path = sensor_csv_path or SENSOR_CSV_PATH

    try:
        if not os.path.exists(CLASS_MODEL_PATH) or not os.path.exists(REG_MODEL_PATH):
            raise FileNotFoundError(
                "Model files not found in ml/models/. Run ml_model.py first "
                "(after data_engineering.py)."
            )

        cls_bundle = joblib.load(CLASS_MODEL_PATH)
        reg_bundle = joblib.load(REG_MODEL_PATH)

        sensor_avgs = load_sensor_averages(sensor_csv_path)
        ow = fetch_openweather(city, OPENWEATHER_API_KEY)
        feature_row = build_feature_row(city, ow)

        os.makedirs(os.path.dirname(TODAY_FEATURES_OUT), exist_ok=True)
        feature_row.to_csv(TODAY_FEATURES_OUT, index=False)

        prediction = predict(feature_row, cls_bundle, reg_bundle)
        report = build_report(city, feature_row, ow, sensor_avgs, prediction)

        return {
            "success": True,
            "report": report,
            "data": {
                **feature_row.iloc[0].to_dict(),
                "predicted_weather_code": prediction["predicted_weather_code"],
                "predicted_weather_label": prediction["predicted_weather_label"],
                "predicted_temp_max": prediction["predicted_temp_max"],
                "esp32_humidity_avg": sensor_avgs.get("esp32_humidity"),
                "esp32_wind_speed_avg": sensor_avgs.get("esp32_wind_speed"),
                "esp32_rain_mm_avg": sensor_avgs.get("esp32_rain_mm"),
            },
        }

    except Exception as e:
        return {"success": False, "report": f"Prediction failed: {e}", "data": {}}


if __name__ == "__main__":
    result = run_predictions()
    print(result["report"])
    if not result["success"]:
        sys.exit(1)
