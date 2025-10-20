# train_insurance_model.py
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Paths
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv("dt/insurance_prediction.csv")  # make sure path is correct
print("✅ Insurance dataset loaded!")

# Encode categorical columns
crop_encoder = LabelEncoder()
soil_encoder = LabelEncoder()

df['Crop'] = crop_encoder.fit_transform(df['Crop'])
df['Soil_Type'] = soil_encoder.fit_transform(df['Soil_Type'])

# Features and target
X = df[['Crop', 'Soil_Type']]
y = df['Risk_Level']

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)
print("✅ Insurance model trained!")

# Save model and encoders
joblib.dump(model, os.path.join(MODELS_DIR, "insurance_model.joblib"))
joblib.dump(crop_encoder, os.path.join(MODELS_DIR, "crop_encoder_ins.joblib"))
joblib.dump(soil_encoder, os.path.join(MODELS_DIR, "soil_encoder_ins.joblib"))
print("✅ Insurance model and encoders saved successfully!")
