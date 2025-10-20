import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

os.makedirs("models", exist_ok=True)

# Load dataset
crop_df = pd.read_csv("dt/crop_recommendation.csv")

# Encode categorical features
le_dict = {}
for col in crop_df.columns:
    if crop_df[col].dtype == "object":
        le = LabelEncoder()
        crop_df[col] = le.fit_transform(crop_df[col])
        le_dict[col] = le

# Features & target
X = crop_df.drop("Crop", axis=1)
y = crop_df["Crop"]

# Encode target
le_crop = LabelEncoder()
y = le_crop.fit_transform(y)

# Train model
model_crop = RandomForestClassifier()
model_crop.fit(X, y)

# Save model & encoder as joblib
joblib.dump(model_crop, "models/crop_model.joblib")
joblib.dump(le_crop, "models/crop_label_encoder.joblib")

# Optional: save feature encoders for future use
joblib.dump(le_dict, "models/crop_feature_encoders.joblib")

print("✅ Crop model and encoders saved!")
