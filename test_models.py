# test_models.py
from predictors import crop_predictor, fertilizer_predictor, water_predictor, insurance_predictor
import joblib
import os

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# Load models
crop_model = joblib.load(os.path.join(MODELS_DIR, "crop_model.joblib"))
crop_le = joblib.load(os.path.join(MODELS_DIR, "crop_label_encoder.joblib"))
soil_le = joblib.load(os.path.join(MODELS_DIR, "soil_encoder.joblib"))

fert_model = joblib.load(os.path.join(MODELS_DIR, "fertilizer_model.joblib"))
fert_encoders = joblib.load(os.path.join(MODELS_DIR, "fertilizer_encoders.joblib"))

water_model = joblib.load(os.path.join(MODELS_DIR, "water_model.joblib"))
water_encoders = joblib.load(os.path.join(MODELS_DIR, "water_encoders.joblib"))

ins_model = joblib.load(os.path.join(MODELS_DIR, "insurance_model.joblib"))
ins_crop_le = joblib.load(os.path.join(MODELS_DIR, "crop_encoder.joblib"))
ins_soil_le = joblib.load(os.path.join(MODELS_DIR, "soil_encoder.joblib"))

# --- Test Crop Prediction ---
sample_crop = crop_predictor.predict_crop(crop_model, crop_le, soil_le,
                                          N=90, P=42, K=43,
                                          temperature=30, rainfall=200, ph=6.5,
                                          soil_type="Clay")
print("🌾 Sample Crop Prediction:", sample_crop)

# --- Test Fertilizer Prediction ---
sample_fert = fertilizer_predictor.predict_fertilizer(fert_model, fert_encoders,
                                                     crop="Rice", soil="Clay",
                                                     stage="Seedling", deficiency="Nitrogen")
print("💊 Sample Fertilizer Prediction:", sample_fert)

# --- Test Water Prediction ---
sample_water = water_predictor.predict_water(water_model, water_encoders,
                                             crop="Rice", soil="Clay", stage="Seedling")
print("💧 Sample Water Requirement (mm):", sample_water)

# --- Test Insurance Prediction ---
sample_insurance = insurance_predictor.predict_insurance(ins_model, ins_crop_le, ins_soil_le,
                                                         crop="Rice", soil="Clay")
print("🛡️ Sample Insurance Risk Level:", sample_insurance)

print("✅ All models loaded and tested successfully!")
