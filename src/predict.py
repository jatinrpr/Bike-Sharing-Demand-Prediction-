"""
Interactive Demand Prediction Script (All 4 Trained Models Side-by-Side)
UCI Bike Sharing Dataset

Usage:
    # Interactive mode (prompts you for inputs)
    python src/predict.py

    # Instant demo with 3 realistic scenarios
    python src/predict.py --demo
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Ensure Keras can initialize even in restricted environments
_keras_cfg = Path.home() / ".keras" / "keras.json"
try:
    if _keras_cfg.exists():
        _keras_cfg.read_text(encoding="utf-8")
except PermissionError:
    os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parent.parent / ".keras_tmp"))

import joblib
import numpy as np
import pandas as pd

from features import engineer_features, FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def build_input_row(
    dteday: str,
    hr: int,
    weathersit: int,
    temp_c: float,
    hum_pct: float,
    windspeed_kmh: float,
    holiday: int = 0,
) -> pd.DataFrame:
    """Convert human-friendly inputs into the exact raw schema expected by engineer_features."""
    dt = pd.to_datetime(dteday)
    # Match UCI weekday encoding: 0=Sun, 1=Mon, ..., 6=Sat
    weekday = (dt.day_of_week + 1) % 7
    yr = 0 if dt.year <= 2011 else 1  # dataset trained on 0=2011, 1=2012
    mnth = dt.month

    # Match actual dataset astronomical seasons verified in Stage 1
    md = (dt.month, dt.day)
    if md >= (12, 21) or md < (3, 21):
        season = 1  # Winter
    elif md < (6, 21):
        season = 2  # Spring
    elif md < (9, 21):
        season = 3  # Summer
    else:
        season = 4  # Fall

    workingday = int((weekday not in (0, 6)) and (holiday == 0))

    raw = pd.DataFrame([{
        "instant": 0,
        "dteday": dt.strftime("%Y-%m-%d"),
        "season": season,
        "yr": yr,
        "mnth": mnth,
        "hr": int(hr),
        "holiday": int(holiday),
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": int(weathersit),
        "temp": float(temp_c) / 41.0,
        "atemp": float(temp_c) / 50.0,
        "hum": float(hum_pct) / 100.0,
        "windspeed": float(windspeed_kmh) / 67.0,
        "casual": 0,
        "registered": 0,
        "cnt": 0,
    }])
    fe = engineer_features(raw)
    return fe[FEATURE_COLUMNS]


def load_models():
    """Load all saved models (LR, DT, RF, ANN)."""
    lr = joblib.load(MODELS_DIR / "linear_regression.joblib")
    dt = joblib.load(MODELS_DIR / "decision_tree.joblib")
    rf = None
    if (MODELS_DIR / "random_forest.joblib").exists():
        rf = joblib.load(MODELS_DIR / "random_forest.joblib")

    ann_model, ann_prep = None, None
    if (MODELS_DIR / "ann_model.keras").exists() and (MODELS_DIR / "ann_preprocessor.joblib").exists():
        try:
            from tensorflow import keras
            ann_model = keras.models.load_model(MODELS_DIR / "ann_model.keras")
            ann_prep = joblib.load(MODELS_DIR / "ann_preprocessor.joblib")
        except Exception as exc:
            print(f"(Note: ANN skipped due to load error: {exc})")

    return lr, dt, rf, ann_model, ann_prep


def predict_all(X: pd.DataFrame, models) -> dict:
    """Predict hourly bike rentals (clipped to >= 0) across all loaded models."""
    lr, dt, rf, ann_model, ann_prep = models
    out = {
        "Linear Regression": float(np.clip(lr.predict(X)[0], 0.0, None)),
        "Decision Tree": float(np.clip(dt.predict(X)[0], 0.0, None)),
    }
    if rf is not None:
        out["Random Forest"] = float(np.clip(rf.predict(X)[0], 0.0, None))
    if ann_model is not None and ann_prep is not None:
        X_enc = ann_prep.transform(X).astype(np.float32)
        out["ANN (Keras)"] = float(np.clip(ann_model.predict(X_enc, verbose=0).ravel()[0], 0.0, None))
    return out


def print_prediction(title: str, preds: dict, context: str) -> None:
    print(f"\n{'=' * 62}")
    print(f"{title}")
    print(f"Input: {context}")
    print(f"{'-' * 62}")
    for name, val in preds.items():
        tag = "  <-- Best RMSE" if name == "ANN (Keras)" else "  <-- Best RMSLE/MAE" if name == "Random Forest" else ""
        print(f"  {name:20s}: {round(val):4d} bikes/hr  (exact: {val:6.1f}){tag}")
    print("=" * 62)


def run_demo(models) -> None:
    scenarios = [
        ("Scenario 1: Weekday Evening Rush Hour (Clear)", "2012-10-09", 17, 1, 22.0, 45.0, 12.0, 0),
        ("Scenario 2: Weekday Overnight Lull (Clear)", "2012-10-09", 3, 1, 14.0, 75.0, 8.0, 0),
        ("Scenario 3: Sunny Saturday Midday (Leisure)", "2012-10-13", 13, 1, 20.0, 40.0, 10.0, 0),
        ("Scenario 4: Rainy Weekday Morning Commute", "2012-10-10", 8, 3, 14.0, 90.0, 22.0, 0),
    ]
    weather_names = {1: "Clear", 2: "Mist/Cloudy", 3: "Light Rain/Snow", 4: "Heavy Rain/Snow"}
    for title, dteday, hr, ws, temp_c, hum_pct, wind, hol in scenarios:
        X = build_input_row(dteday, hr, ws, temp_c, hum_pct, wind, hol)
        preds = predict_all(X, models)
        ctx = f"{dteday} {hr:02d}:00 | {weather_names[ws]} | {temp_c}°C | {hum_pct}% hum | {wind} km/h wind"
        print_prediction(title, preds, ctx)


def run_interactive(models) -> None:
    print("\nEnter conditions to predict hourly bike demand (press Enter for defaults):\n")
    dteday = input("Date (YYYY-MM-DD) [2012-10-09]: ").strip() or "2012-10-09"
    hr = int(input("Hour of day (0-23) [17]: ").strip() or "17")
    weathersit = int(input("Weather (1=Clear, 2=Mist/Cloudy, 3=Light Rain/Snow, 4=Heavy) [1]: ").strip() or "1")
    temp_c = float(input("Temperature in Celsius [22]: ").strip() or "22")
    hum_pct = float(input("Humidity in % (1-100) [45]: ").strip() or "45")
    windspeed_kmh = float(input("Windspeed in km/h [12]: ").strip() or "12")
    holiday = int(input("Holiday? (0=No, 1=Yes) [0]: ").strip() or "0")

    X = build_input_row(dteday, hr, weathersit, temp_c, hum_pct, windspeed_kmh, holiday)
    preds = predict_all(X, models)
    ctx = f"{dteday} {hr:02d}:00 | weathersit={weathersit} | {temp_c}°C | {hum_pct}% hum | {windspeed_kmh} km/h | holiday={holiday}"
    print_prediction("CUSTOM DEMAND PREDICTION", preds, ctx)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict hourly bike sharing demand from custom inputs")
    parser.add_argument("--demo", action="store_true", help="Run 4 built-in example scenarios instead of prompting")
    args = parser.parse_args()

    models = load_models()
    if args.demo:
        run_demo(models)
    else:
        run_interactive(models)


if __name__ == "__main__":
    main()
