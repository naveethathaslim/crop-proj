# water_predictor.py
import os
import pandas as pd
import joblib

# === Paths ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "../models")
os.makedirs(MODELS_DIR, exist_ok=True)

# === Load model and encoders ===
def load_water_model():
    model_path = os.path.join(MODELS_DIR, "water_model.joblib")
    label_enc_path = os.path.join(MODELS_DIR, "water_label_encoder.joblib")

    model = joblib.load(model_path)
    label_encoder = joblib.load(label_enc_path)
    return model, label_encoder

model, le = load_water_model()

# === Prediction function ===
def predict_water(crop, soil_type, crop_stage):
    """
    Predict water requirement for a crop based on soil type and stage.
    """
    allowed_values = le.classes_.tolist()

    # Check inputs
    for val in [crop, soil_type, crop_stage]:
        if val not in allowed_values:
            print(f"❌ Invalid input: {val}")
            print(f"✅ Allowed values: {allowed_values}")
            return None

    # Encode inputs
    encoded_input = [le.transform([crop])[0],
                     le.transform([soil_type])[0],
                     le.transform([crop_stage])[0]]

    # Predict
    prediction = model.predict([encoded_input])[0]
    print(f"💧 Predicted Water Requirement: {prediction:.2f} Liters/m²")
    return prediction

# === Optional Test Example ===
if __name__ == "__main__":
    crop_input = input("Enter Crop: ").strip().title()
    soil_input = input("Enter Soil Type: ").strip().title()
    stage_input = input("Enter Crop Stage: ").strip().title()
    predict_water(crop_input, soil_input, stage_input)
