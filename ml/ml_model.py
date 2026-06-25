"""
ml_model.py

Trains the two models app.py and run_predictions.py both load:
    - weather_class_model.pkl : XGBClassifier, predicts tomorrow's weather
                                 class (0-3: Clear, Overcast, Drizzle, Rain;
                                 class 4 "Other" exists in the label space but
                                 had zero examples in this dataset)
    - temp_forecast_model.pkl : XGBRegressor, predicts tomorrow's
                                 temperature_2m_max

Input:
    ml/data/processed_features.csv  (built by data_engineering.py)

Output:
    ml/models/weather_class_model.pkl
    ml/models/temp_forecast_model.pkl

Each .pkl is a dict: {"model": ..., "scaler": ..., "features": [...]}
This exact shape is what app.py's execute_prediction() / run_predictions.py
expect when they call joblib.load(...).get("model", bundle) etc.

Run:
    python ml_model.py
"""

import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from xgboost import XGBClassifier, XGBRegressor

from data_engineering import CLASSIFIER_FEATURES, REGRESSOR_FEATURES

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES_CSV = os.path.join(SCRIPT_DIR, "data", "processed_features.csv")
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")

# Most recent two years held out as a real-world-style test split, matching
# the report's "2023-2024 reserved for evaluation" approach.
TEST_YEARS = (2023, 2024)


def load_split():
    df = pd.read_csv(FEATURES_CSV, parse_dates=["date"])
    test_mask = df["date"].dt.year.isin(TEST_YEARS)
    train_df = df[~test_mask].reset_index(drop=True)
    test_df = df[test_mask].reset_index(drop=True)
    print(f"Train rows: {len(train_df)}  |  Test rows ({TEST_YEARS}): {len(test_df)}")
    return train_df, test_df


def train_classifier(train_df, test_df):
    print("\n--- Training XGBClassifier (weather_class) ---")
    X_train = train_df[CLASSIFIER_FEATURES]
    y_train = train_df["target_weather_class"]
    X_test = test_df[CLASSIFIER_FEATURES]
    y_test = test_df["target_weather_class"]

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
    )
    model.fit(X_train_s, y_train)

    preds = model.predict(X_test_s)
    acc = accuracy_score(y_test, preds)
    print(f"Test accuracy: {acc * 100:.2f}%")

    return {"model": model, "scaler": scaler, "features": CLASSIFIER_FEATURES}


def train_regressor(train_df, test_df):
    print("\n--- Training XGBRegressor (target_temp_max) ---")
    X_train = train_df[REGRESSOR_FEATURES]
    y_train = train_df["target_temp_max"]
    X_test = test_df[REGRESSOR_FEATURES]
    y_test = test_df["target_temp_max"]

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
    )
    model.fit(X_train_s, y_train)

    preds = model.predict(X_test_s)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"Test MAE: {mae:.3f} C  |  R2: {r2:.3f}")

    return {"model": model, "scaler": scaler, "features": REGRESSOR_FEATURES}


def main():
    if not os.path.exists(FEATURES_CSV):
        raise FileNotFoundError(
            f"{FEATURES_CSV} not found. Run data_engineering.py first."
        )

    os.makedirs(MODELS_DIR, exist_ok=True)
    train_df, test_df = load_split()

    cls_bundle = train_classifier(train_df, test_df)
    reg_bundle = train_regressor(train_df, test_df)

    cls_path = os.path.join(MODELS_DIR, "weather_class_model.pkl")
    reg_path = os.path.join(MODELS_DIR, "temp_forecast_model.pkl")
    joblib.dump(cls_bundle, cls_path)
    joblib.dump(reg_bundle, reg_path)

    print(f"\nSaved {cls_path}")
    print(f"Saved {reg_path}")


if __name__ == "__main__":
    main()
