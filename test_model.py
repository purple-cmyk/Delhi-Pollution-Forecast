
from pathlib import Path
import xgboost as xgb
import json
import time

MODEL_DIR = Path("models/xgboost")

pollutants = [
    "co", "no", "no2", "o3",
    "so2", "pm2_5", "pm10", "nh3"
]

with open(MODEL_DIR / "features.json") as f:
    feature_names = json.load(f)

models = {}

for pollutant in pollutants:

    model = xgb.XGBRegressor()

    model.load_model(
        str(MODEL_DIR / f"{pollutant}.json")
    )

    models[pollutant] = model

    print(f"Loaded: {pollutant}")

print("\nAll eight XGBoost models loaded!")

print("Feature count:", len(feature_names))
