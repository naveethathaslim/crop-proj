# train_models.py
from predictors import crop_predictor, fertilizer_predictor, water_predictor, insurance_predictor

# Train all models
crop_predictor.train_crop_model()
fertilizer_predictor.train_fertilizer_model()
water_predictor.train_water_model()
insurance_predictor.train_insurance_model()

print("✅ All models trained and saved in 'models/' folder!")
