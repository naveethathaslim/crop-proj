# insurance_predictor.py
import os
import pandas as pd
import joblib

# === Paths ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "../models")
os.makedirs(MODELS_DIR, exist_ok=True)

# === Load model and encoders ===
def load_insurance_model():
    model_path = os.path.join(MODELS_DIR, "insurance_model.joblib")
    crop_enc_path = os.path.join(MODELS_DIR, "crop_encoder.joblib")
    soil_enc_path = os.path.join(MODELS_DIR, "soil_encoder.joblib")

    model = joblib.load(model_path)
    crop_encoder = joblib.load(crop_enc_path)
    soil_encoder = joblib.load(soil_enc_path)
    return model, crop_encoder, soil_encoder

model, crop_encoder, soil_encoder = load_insurance_model()

# === Prediction function ===
def predict_insurance(crop, soil_type):
    """
    Predict insurance risk level based on crop and soil type.
    """
    allowed_crops = crop_encoder.classes_.tolist()
    allowed_soils = soil_encoder.classes_.tolist()

    if crop not in allowed_crops or soil_type not in allowed_soils:
        print("❌ Invalid input. Allowed values are:")
        print(f"🌾 Crop: {allowed_crops}")
        print(f"🌱 Soil_Type: {allowed_soils}")
        return None

    encoded_crop = crop_encoder.transform([crop])[0]
    encoded_soil = soil_encoder.transform([soil_type])[0]

    X = pd.DataFrame([[encoded_crop, encoded_soil]], columns=['Crop', 'Soil_Type'])
    prediction = model.predict(X)[0]
    return prediction

# === Optional Test Example ===
if __name__ == "__main__":
    crop_input = input("Enter Crop: ").strip().title()
    soil_input = input("Enter Soil Type: ").strip().title()
    risk = predict_insurance(crop_input, soil_input)
    if risk is not None:
        print(f"🔍 Predicted Risk Level: {risk}")
