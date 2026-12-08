
import warnings
warnings.filterwarnings("ignore")

import time
import numpy as np
import pandas as pd

import cupy as cp

from cuml.linear_model import LinearRegression
from cuml.neighbors import KNeighborsRegressor
from cuml.svm import SVR
from cuml.ensemble import RandomForestRegressor
from cuml.preprocessing import StandardScaler

from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from pathlib import Path
import json

MODEL_DIR = Path("models/xgboost")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# CONFIGURATION
# ==========================================

CSV_PATH = "/mnt/c/Users/Acer/Desktop/route/data/delhi_aqi.csv"

POLLUTANTS = [
    "co", "no", "no2", "o3",
    "so2", "pm2_5", "pm10", "nh3"
]

LAGS = [1, 2, 3, 6, 12, 24, 48, 168]

ROLLING_WINDOWS = [3, 6, 12, 24, 72]

TRAIN_RATIO = 0.80

RANDOM_STATE = 42


# ==========================================
# GPU INFORMATION
# ==========================================

print("\n" + "=" * 65)
print("DELHI AIR QUALITY PREDICTION")
print("=" * 65)

gpu = cp.cuda.runtime.getDeviceProperties(0)

print("GPU:", gpu["name"])
print("cuML version:", __import__("cuml").__version__)


# ==========================================
# LOAD DATA
# ==========================================

print("\n[1] Loading dataset...")

df = pd.read_csv(CSV_PATH)

df["date"] = pd.to_datetime(df["date"], errors="coerce")

df = df.dropna(subset=["date"])

df = df.sort_values("date")
df = df.drop_duplicates(subset=["date"])

df = df[["date"] + POLLUTANTS]

for col in POLLUTANTS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df[POLLUTANTS] = df[POLLUTANTS].replace(
    [np.inf, -np.inf], np.nan
)

# Forward-fill only: never interpolate using future observations.
df[POLLUTANTS] = df[POLLUTANTS].ffill(limit=3)

print("Dataset shape:", df.shape)
print("Date range:", df["date"].min(), "to", df["date"].max())


# ==========================================
# FEATURE ENGINEERING
# ==========================================

print("\n[2] Generating time-series features...")

features = pd.DataFrame(index=df.index)

dates = df["date"]

features["hour"] = dates.dt.hour
features["day"] = dates.dt.day
features["weekday"] = dates.dt.dayofweek
features["month"] = dates.dt.month
features["year"] = dates.dt.year

# Cyclical time features

features["hour_sin"] = np.sin(
    2 * np.pi * features["hour"] / 24
)

features["hour_cos"] = np.cos(
    2 * np.pi * features["hour"] / 24
)

features["month_sin"] = np.sin(
    2 * np.pi * features["month"] / 12
)

features["month_cos"] = np.cos(
    2 * np.pi * features["month"] / 12
)

# Pollutant lag features

for col in POLLUTANTS:

    for lag in LAGS:
        features[f"{col}_lag_{lag}"] = df[col].shift(lag)

    for window in ROLLING_WINDOWS:

        features[f"{col}_rolling_mean_{window}"] = (
            df[col].rolling(window).mean()
        )

        features[f"{col}_rolling_std_{window}"] = (
            df[col].rolling(window).std()
        )

# Current pollutant readings

for col in POLLUTANTS:
    features[f"{col}_current"] = df[col]

# Predict next observation

targets = df[POLLUTANTS].shift(-1)

data = pd.concat(
    [features, targets.add_prefix("target_")],
    axis=1
)

data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna()

X = data[features.columns].to_numpy(dtype=np.float32)

Y = data[
    [f"target_{col}" for col in POLLUTANTS]
].to_numpy(dtype=np.float32)

print("Feature count:", X.shape[1])
print("Samples:", len(X))


# ==========================================
# CHRONOLOGICAL TRAIN/TEST SPLIT
# ==========================================

print("\n[3] Splitting dataset...")

split = int(len(X) * TRAIN_RATIO)

X_train = X[:split]
X_test = X[split:]

Y_train = Y[:split]
Y_test = Y[split:]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# METRICS
# ==========================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual).ravel()
    predicted = np.asarray(predicted).ravel()

    error = actual - predicted

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))

    ss_res = np.sum(error ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)

    r2 = (
        1 - ss_res / ss_tot
        if ss_tot > 0 else np.nan
    )

    return mae, rmse, r2


# ==========================================
# MODELS
# ==========================================


def get_models():

    return {
        "XGBoost GPU": (
            XGBRegressor(
                n_estimators=500,
                max_depth=8,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.85,
                objective="reg:squarederror",
                tree_method="hist",
                device="cuda",
                random_state=42,
                n_jobs=4
            ),
            False
        )
    }


# ==========================================
# BASELINE
# ==========================================

print("\n[4] Evaluating persistence baseline...")

results = []

for j, pollutant in enumerate(POLLUTANTS):

    # Current observation predicts next observation.
    # The current values are the last eight feature columns.
    actual = Y_test[:, j]
    predicted = X_test[:, -8 + j]

    mae, rmse, r2 = calculate_metrics(
        actual, predicted
    )

    results.append({
        "Model": "Persistence Baseline",
        "Pollutant": pollutant,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Time": 0.0
    })


# ==========================================
# TRAIN AND TEST EVERY MODEL
# ==========================================

print("\n[5] Training GPU models...")

for model_name, (model_template, use_scaling) in get_models().items():

    print("\n" + "-" * 65)
    print("MODEL:", model_name)
    print("-" * 65)

    for j, pollutant in enumerate(POLLUTANTS):

        print(f"\nTraining for {pollutant}...")

        start = time.time()

        model = model_template

        xtr = X_train
        xte = X_test

        scaler = None

        if use_scaling:

            scaler = StandardScaler()

            xtr = scaler.fit_transform(X_train)
            xte = scaler.transform(X_test)

        ytr = Y_train[:, j]

        model.fit(xtr, ytr)
        # Save trained XGBoost model
        model_path = MODEL_DIR / f"{pollutant}.json"
        model.save_model(str(model_path))

        print(f"Model saved: {model_path}")
        predictions = model.predict(xte)

        with open(MODEL_DIR / "features.json", "w") as f:
            json.dump(list(features.columns), f, indent=4)

        # Handle CuPy/cuML output safely.
        if hasattr(predictions, "get"):
            predictions = predictions.get()
        elif hasattr(predictions, "to_numpy"):
            predictions = predictions.to_numpy()

        predictions = np.asarray(predictions).reshape(-1)

        actual = Y_test[:, j]

        mae, rmse, r2 = calculate_metrics(
            actual, predictions
        )

        elapsed = time.time() - start

        results.append({
            "Model": model_name,
            "Pollutant": pollutant,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Time": elapsed
        })

        print(
            f"MAE: {mae:.4f} | "
            f"RMSE: {rmse:.4f} | "
            f"R2: {r2:.4f} | "
            f"Time: {elapsed:.2f}s"
        )


# ==========================================
# RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n\n" + "=" * 90)
print("COMPLETE MODEL BENCHMARK RESULTS")
print("=" * 90)

print(
    results_df.sort_values(
        ["Pollutant", "RMSE"]
    ).to_string(index=False)
)

# Save complete results

results_df.to_csv(
    "model_benchmark_results.csv",
    index=False
)


# ==========================================
# FIND BEST MODEL PER POLLUTANT
# ==========================================

print("\n\n" + "=" * 75)
print("BEST MODEL FOR EACH POLLUTANT")
print("=" * 75)

best_models = []

for pollutant in POLLUTANTS:

    subset = results_df[
        results_df["Pollutant"] == pollutant
    ]

    best = subset.loc[subset["RMSE"].idxmin()]

    best_models.append(best)

    print(
        f"{pollutant.upper():8} -> "
        f"{best['Model']:25} "
        f"RMSE: {best['RMSE']:.4f} "
        f"R2: {best['R2']:.4f}"
    )


# ==========================================
# BEST OVERALL MODEL
# ==========================================

print("\n\n" + "=" * 75)
print("BEST OVERALL MODEL")
print("=" * 75)

best_df = pd.DataFrame(best_models)

# Normalize MAE by the training standard deviation
# of each pollutant to avoid scale bias.

target_stds = {
    pollutant: max(
        float(np.std(Y_train[:, j])),
        1e-8
    )
    for j, pollutant in enumerate(POLLUTANTS)
}

best_df = best_df.copy()

best_df["Normalized_MAE"] = [
    row["MAE"] / target_stds[row["Pollutant"]]
    for _, row in best_df.iterrows()
]

overall = (
    best_df.groupby("Model")["Normalized_MAE"]
    .mean()
    .sort_values()
)

for name, score in overall.items():
    print(f"{name:30} Score: {score:.6f}")

winner = overall.index[0]

print("\n" + "=" * 75)
print("🏆 WINNER:", winner)
print("=" * 75)

print("\nResults saved to model_benchmark_results.csv")
