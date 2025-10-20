# fertilizer_predictor.py
import os
import joblib

# === Paths ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "../models")
os.makedirs(MODELS_DIR, exist_ok=True)

# === Load model and encoders ===
def load_fertilizer_model():
    model_path = os.path.join(MODELS_DIR, "fertilizer_model.joblib")
    le_target_path = os.path.join(MODELS_DIR, "fertilizer_label_encoder.joblib")
    le_dict_path = os.path.join(MODELS_DIR, "fertilizer_feature_encoders.joblib")

    model = joblib.load(model_path)
    le_target = joblib.load(le_target_path)
    le_dict = joblib.load(le_dict_path)
    return model, le_target, le_dict

model, le_target, le_dict = load_fertilizer_model()


# === Prediction function ===
def predict_fertilizer(crop, soil_type, crop_stage, deficiency):
    """
    Predict the best fertilizer based on crop, soil, stage, and nutrient deficiency.
    """
    input_data = {
        "Crop": crop,
        "Soil_Type": soil_type,
        "Crop_Stage": crop_stage,
        "Nutrient_Deficiency": deficiency
    }

    # Encode features using LabelEncoders
    for col in input_data:
        le = le_dict[col]
        try:
            input_data[col] = le.transform([input_data[col]])[0]
        except ValueError:
            print(f"❌ Invalid value for {col}: {input_data[col]}")
            print("✅ Allowed values:", list(le.classes_))
            return None

    # Prepare feature list for prediction
    features = [[
        input_data["Crop"],
        input_data["Soil_Type"],
        input_data["Crop_Stage"],
        input_data["Nutrient_Deficiency"]
    ]]

    # Predict and decode
    prediction_encoded = model.predict(features)[0]
    prediction = le_target.inverse_transform([prediction_encoded])[0]
    return prediction


# === Optional Test Example ===
if __name__ == "__main__":
    result = predict_fertilizer("Rice", "Clay", "Seedling", "Nitrogen")
    if result:
        print("🌱 Recommended Fertilizer:", result)
