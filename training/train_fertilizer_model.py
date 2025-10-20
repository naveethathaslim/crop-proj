# train_fertilizer_model.py
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# --- Paths ---
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# --- Load dataset ---
df = pd.read_csv("dt/fertilizer_recommendation.csv")
print("✅ Fertilizer dataset loaded!")

# --- Encode categorical columns ---
le_dict = {}
for col in ["Crop", "Soil_Type", "Crop_Stage", "Nutrient_Deficiency"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# Encode target column
target_column = "Recommended_Fertilizer"
le_target = LabelEncoder()
df[target_column] = le_target.fit_transform(df[target_column])

# --- Split features and target ---
X = df.drop(target_column, axis=1)
y = df[target_column]

# --- Train model ---
model = RandomForestClassifier(random_state=42)
model.fit(X, y)
print("✅ Fertilizer model trained!")

# --- Save model and encoders ---
joblib.dump(model, os.path.join(MODELS_DIR, "fertilizer_model.joblib"))
joblib.dump(le_target, os.path.join(MODELS_DIR, "fertilizer_label_encoder.joblib"))
joblib.dump(le_dict, os.path.join(MODELS_DIR, "fertilizer_feature_encoders.joblib"))

print("✅ Fertilizer model and encoders saved successfully!")
