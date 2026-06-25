"""
app.py

Flask dashboard. Serves the frontend and exposes the single button-click
inference route. All model-loading / feature-prep / forecasting logic lives
in ml/run_predictions.py -- this file just imports and calls it, so there is
one source of truth instead of two copies of the same prediction code.

Routes:
    GET  /              -> renders the dashboard (templates/index.html)
    GET  /sensor_data    -> latest ESP32 readings (data/sensor_data.csv) as
                            JSON, for the live graphs
    POST /run_prediction -> runs ml/run_predictions.py's run_predictions(),
                            returns the narrative report + structured data

Run:
    python app.py
    -> open http://localhost:5000
"""

import os
import sys
import json
import pandas as pd
from flask import Flask, render_template, jsonify

# This file lives in web/. ml/ is a sibling folder one level up -- add it to
# the import path so we can import run_predictions.py directly instead of
# duplicating its logic here.
WEB_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.join(WEB_DIR, "..", "ml")
sys.path.insert(0, ML_DIR)

from run_predictions import run_predictions  # noqa: E402

# sensor_data.csv lives in the shared top-level data/ folder (written by
# ingest/data_receiver.py), not inside web/.
SENSOR_CSV_PATH = os.path.join(WEB_DIR, "..", "data", "sensor_data.csv")

app = Flask(__name__)


@app.route("/")
def index():
    """Serves the main dashboard page."""
    return render_template("index.html")


@app.route("/sensor_data", methods=["GET"])
def sensor_data():
    """Returns today's raw ESP32 readings for the live graphs. The dashboard
    polls this for the temperature/humidity/air-quality charts -- separate
    from the ML forecast, which is triggered explicitly via /run_prediction."""
    try:
        if not os.path.exists(SENSOR_CSV_PATH):
            return jsonify({"success": True, "sensor_data": []})

        df = pd.read_csv(SENSOR_CSV_PATH, on_bad_lines="skip")
        graph_cols = ["timestamp", "temperature", "humidity", "air_quality_raw"]
        for col in graph_cols:
            if col not in df.columns:
                df[col] = 0
        df = df[graph_cols].dropna()

        return jsonify({
            "success": True,
            "sensor_data": json.loads(df.to_json(orient="records")),
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/run_prediction", methods=["POST"])
def run_prediction():
    """Button-click endpoint. Delegates entirely to
    ml/run_predictions.run_predictions(), which:
        - averages today's ESP32 readings (humidity/wind/rain only)
        - pulls live OpenWeather data for the configured city
        - runs both XGBoost models
        - returns a reporter-style narrative + the structured prediction
    """
    try:
        result = run_predictions(sensor_csv_path=SENSOR_CSV_PATH)
        status = 200 if result.get("success") else 500
        return jsonify(result), status
    except Exception as e:
        return jsonify({"success": False, "report": f"Prediction failed: {e}", "data": {}}), 500


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
