# train_water_model.py
import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import joblib

# === Paths ===
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# === Load dataset ===
df = pd.read_csv("dt/water_requirement.csv")
print("✅ Water dataset loaded!")

# === Encode categorical columns ===
crop_encoder = LabelEncoder()
soil_encoder = LabelEncoder()
stage_encoder = LabelEncoder()

df["Crop"] = crop_encoder.fit_transform(df["Crop"])
df["Soil Type"] = soil_encoder.fit_transform(df["Soil Type"])
df["Crop Stage"] = stage_encoder.fit_transform(df["Crop Stage"])

# === Features & target ===
X = df[["Crop", "Soil Type", "Crop Stage"]]
y = df["Water Requirement (in mm)"]

# === Train model ===
model = RandomForestRegressor(random_state=42)
model.fit(X, y)

# === Save model and encoders using joblib ===
joblib.dump(model, os.path.join(MODELS_DIR, "water_model.joblib"))
joblib.dump(crop_encoder, os.path.join(MODELS_DIR, "water_crop_encoder.joblib"))
joblib.dump(soil_encoder, os.path.join(MODELS_DIR, "water_soil_encoder.joblib"))
joblib.dump(stage_encoder, os.path.join(MODELS_DIR, "stage_encoder.joblib"))

print("✅ Water model and encoders saved successfully!")
