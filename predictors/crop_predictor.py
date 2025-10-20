# crop_predictor.py
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# === Paths ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "../models")
os.makedirs(MODELS_DIR, exist_ok=True)

# === Load model and encoders if exist ===
def load_crop_model():
    model_path = os.path.join(MODELS_DIR, "crop_model.joblib")
    label_encoder_path = os.path.join(MODELS_DIR, "crop_label_encoder.joblib")
    soil_encoder_path = os.path.join(MODELS_DIR, "soil_encoder.joblib")
    season_encoder_path = os.path.join(MODELS_DIR, "season_encoder.joblib")

    crop_model = joblib.load(model_path) if os.path.exists(model_path) else None
    crop_label_encoder = joblib.load(label_encoder_path) if os.path.exists(label_encoder_path) else None

    soil_encoder = joblib.load(soil_encoder_path) if os.path.exists(soil_encoder_path) else None
    season_encoder = joblib.load(season_encoder_path) if os.path.exists(season_encoder_path) else None

    return crop_model, crop_label_encoder, soil_encoder, season_encoder


# === Prediction Function ===
def predict_crop(N, P, K, temperature, humidity, ph, rainfall, soil_type=None, season=None):
    crop_model, crop_label_encoder, soil_encoder, season_encoder = load_crop_model()
    if crop_model is None or crop_label_encoder is None:
        raise ValueError("❌ Crop model or label encoder not found. Train the model first.")

    # Prepare input data
    input_data = pd.DataFrame([{
        "N": N,
        "P": P,
        "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall,
        "soil_type": soil_type,
        "season": season
    }])

    # Encode categorical features
    if soil_encoder and soil_type is not None:
        input_data["soil_type"] = soil_encoder.transform([soil_type])
    if season_encoder and season is not None:
        input_data["season"] = season_encoder.transform([season])

    # Ensure all expected features are present
    expected_features = crop_model.feature_names_in_
    for col in expected_features:
        if col not in input_data.columns:
            input_data[col] = 0
    input_data = input_data[expected_features]

    # Predict crop
    prediction = crop_model.predict(input_data)[0]
    predicted_crop = crop_label_encoder.inverse_transform([prediction])[0]
    return predicted_crop


# === Train & Save Function ===
def train_crop_model(csv_path):
    df = pd.read_csv(csv_path)
    X = df.drop("label", axis=1)
    y = df["label"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Save model and encoders
    joblib.dump(model, os.path.join(MODELS_DIR, "crop_model.joblib"))
    joblib.dump(label_encoder, os.path.join(MODELS_DIR, "crop_label_encoder.joblib"))

    # Optional: save encoders for categorical features if present
    if "soil_type" in X.columns:
        soil_enc = LabelEncoder()
        X["soil_type"] = soil_enc.fit_transform(X["soil_type"])
        joblib.dump(soil_enc, os.path.join(MODELS_DIR, "soil_encoder.joblib"))
    if "season" in X.columns:
        season_enc = LabelEncoder()
        X["season"] = season_enc.fit_transform(X["season"])
        joblib.dump(season_enc, os.path.join(MODELS_DIR, "season_encoder.joblib"))

    acc = model.score(X_test, y_test)
    print(f"✅ Model trained successfully! Accuracy: {acc*100:.2f}%")
    return model, label_encoder
