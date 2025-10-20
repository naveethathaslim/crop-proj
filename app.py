# app.py
import streamlit as st
import joblib
import pandas as pd
from utils import estimate_cost, send_whatsapp, get_weather

# -------------------- Load Models --------------------
# Crop
crop_model = joblib.load("models/crop_model.joblib")
crop_encoder = joblib.load("models/crop_encoder.joblib")
soil_encoder = joblib.load("models/soil_encoder.joblib")

# Fertilizer
fert_model = joblib.load("models/fertilizer_model.joblib")
fert_label_encoder = joblib.load("models/fertilizer_label_encoder.joblib")
fert_feature_encoders = joblib.load("models/fertilizer_feature_encoders.joblib")

# Water
water_model = joblib.load("models/water_model.joblib")
water_crop_encoder = joblib.load("models/water_crop_encoder.joblib")
water_soil_encoder = joblib.load("models/water_soil_encoder.joblib")
stage_encoder = joblib.load("models/stage_encoder.joblib")

# Insurance
insurance_model = joblib.load("models/insurance_model.joblib")
insurance_crop_encoder = joblib.load("models/crop_encoder_ins.joblib")
insurance_soil_encoder = joblib.load("models/soil_encoder_ins.joblib")

# -------------------- Language Selection --------------------
lang = st.selectbox("🌐 Select Language / மொழி / भाषा", ["English", "Tamil", "Hindi"])

def translate(text):
    translations = {
        "Tamil": {
            "Crop Recommendation": "பயிர் பரிந்துரை",
            "Fertilizer Recommendation": "உர பரிந்துரை",
            "Water Requirement Estimator": "நீர் தேவைகள் கணிப்பான்",
            "Insurance Risk Predictor": "காப்பீட்டு ஆபத்து கணிப்பான்",
            "Soil Type": "மண்ணின் வகை",
            "Nitrogen (N)": "நைட்ரஜன் (N)",
            "Phosphorus (P)": "பாஸ்பரஸ் (P)",
            "Potassium (K)": "பொட்டாசியம் (K)",
            "Rainfall (mm)": "மழை (மிமீ)",
            "pH Value": "pH மதிப்பு",
            "Temperature (°C)": "வெப்பநிலை (°C)",
            "Field Area (acres)": "நில அளவு (எக்கர்)",
            "Farmer Phone Number (optional)": "விவசாயி தொலைபேசி எண் (விருப்பம்)"
        },
        "Hindi": {
            "Crop Recommendation": "फसल सिफारिश",
            "Fertilizer Recommendation": "उर्वरक सिफारिश",
            "Water Requirement Estimator": "पानी की आवश्यकता अनुमानक",
            "Insurance Risk Predictor": "बीमा जोखिम पूर्वानुमान",
            "Soil Type": "मृदा प्रकार",
            "Nitrogen (N)": "नाइट्रोजन (N)",
            "Phosphorus (P)": "फॉस्फोरस (P)",
            "Potassium (K)": "पोटैशियम (K)",
            "Rainfall (mm)": "वर्षा (मिमी)",
            "pH Value": "pH मान",
            "Temperature (°C)": "तापमान (°C)",
            "Field Area (acres)": "क्षेत्रफल (एकड़)",
            "Farmer Phone Number (optional)": "किसान फोन नंबर (वैकल्पिक)"
        }
    }
    if lang == "English":
        return text
    return translations.get(lang, {}).get(text, text)


# -------------------- App Layout --------------------
st.set_page_config(page_title="Yield Max 🌾", layout="wide")
st.title("🌾 Yield Max: Smart Farming Assistant")
st.markdown("🚀 Empowering farmers with AI for smarter **crop, fertilizer, water**, and **insurance** decisions.")
st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    translate("Crop Recommendation"),
    translate("Fertilizer Recommendation"),
    translate("Water Requirement Estimator"),
    translate("Insurance Risk Predictor")
])

# -------------------- CROP TAB --------------------
with tab1:
    st.subheader(translate("Crop Recommendation"))
    city = st.text_input("🏙️ City / நகரம் / शहर")

    # prevent NoneType error
    weather_data = get_weather(city) if city else {}
    if weather_data is None:
        weather_data = {}

    col1, col2 = st.columns(2)
    with col1:
        soil = st.selectbox(translate("Soil Type"), soil_encoder.classes_, key="crop_soil")
        nitrogen = st.number_input(translate("Nitrogen (N)"), min_value=0, value=weather_data.get("N", 0))
        phosphorus = st.number_input(translate("Phosphorus (P)"), min_value=0, value=weather_data.get("P", 0))
        potassium = st.number_input(translate("Potassium (K)"), min_value=0, value=weather_data.get("K", 0))
    with col2:
        rainfall = st.number_input(translate("Rainfall (mm)"), min_value=0.0, value=weather_data.get("rainfall", 0.0))
        ph = st.number_input(translate("pH Value"), min_value=0.0, max_value=14.0, value=weather_data.get("pH", 6.5))
        temperature = st.number_input(translate("Temperature (°C)"), min_value=-10.0, value=weather_data.get("temperature", 25.0))

    if st.button("🔍 Predict Best Crop", key="predict_crop"):
        soil_encoded = soil_encoder.transform([soil])[0]
        input_data = pd.DataFrame([[soil_encoded, nitrogen, phosphorus, potassium, rainfall, ph, temperature]],
                                  columns=['Soil_Type', 'Nitrogen', 'Phosphorus', 'Potassium', 'Rainfall', 'pH', 'Temperature'])
        prediction = crop_model.predict(input_data)[0]
        crop_name = crop_encoder.inverse_transform([prediction])[0]
        st.success(f"✅ Recommended Crop: **{crop_name}**")

# -------------------- FERTILIZER TAB --------------------
with tab2:
    st.subheader(translate("Fertilizer Recommendation"))
    col1, col2 = st.columns(2)
    with col1:
        crop = st.selectbox("🌿 Crop", fert_feature_encoders["Crop"].classes_, key="fert_crop")
        soil = st.selectbox(translate("Soil Type"), fert_feature_encoders["Soil_Type"].classes_, key="fert_soil")
    with col2:
        stage = st.selectbox("📅 Crop Stage", fert_feature_encoders["Crop_Stage"].classes_, key="fert_stage")
        deficiency = st.selectbox("⚠️ Nutrient Deficiency", fert_feature_encoders["Nutrient_Deficiency"].classes_, key="fert_def")

    area = st.number_input(translate("Field Area (acres)"), min_value=0.0)
    farmer_number = st.text_input(translate("Farmer Phone Number (optional)"))

    if st.button("🧪 Get Fertilizer Recommendation", key="predict_fert"):
        input_data = pd.DataFrame([[crop, soil, stage, deficiency]],
                                  columns=["Crop","Soil_Type","Crop_Stage","Nutrient_Deficiency"])
        input_data["Crop"] = fert_feature_encoders["Crop"].transform(input_data["Crop"])
        input_data["Soil_Type"] = fert_feature_encoders["Soil_Type"].transform(input_data["Soil_Type"])
        input_data["Crop_Stage"] = fert_feature_encoders["Crop_Stage"].transform(input_data["Crop_Stage"])
        input_data["Nutrient_Deficiency"] = fert_feature_encoders["Nutrient_Deficiency"].transform(input_data["Nutrient_Deficiency"])

        prediction = fert_model.predict(input_data)[0]
        fert_name = fert_label_encoder.inverse_transform([prediction])[0]

        total_cost = estimate_cost(crop, fert_name, area)
        st.success(f"🌱 Recommended Fertilizer: {fert_name} | Estimated Cost: ₹{total_cost:.2f}")

        if farmer_number:
            msg = f"🌾 Fertilizer Recommendation: {fert_name}, Cost: ₹{total_cost:.2f}"
            send_whatsapp(msg, farmer_number)


# -------------------- WATER TAB --------------------
with tab3:
    st.subheader(translate("Water Requirement Estimator"))
    col1, col2 = st.columns(2)
    with col1:
        crop = st.selectbox("🌾 Crop", water_crop_encoder.classes_, key="water_crop")
        soil = st.selectbox(translate("Soil Type"), water_soil_encoder.classes_, key="water_soil")
    with col2:
        stage = st.selectbox("📅 Crop Stage", stage_encoder.classes_, key="water_stage")
        area = st.number_input(translate("Field Area (acres)"), min_value=0.0, key="field_area")

    if st.button("💧 Estimate Water Need", key="predict_water"):
        crop_encoded = water_crop_encoder.transform([crop])[0]
        soil_encoded = water_soil_encoder.transform([soil])[0]
        stage_encoded = stage_encoder.transform([stage])[0]
        input_df = pd.DataFrame([[crop_encoded, soil_encoded, stage_encoded]],
                                columns=["Crop", "Soil Type", "Crop Stage"])
        prediction = water_model.predict(input_df)[0]
        total_water = prediction * area
        st.success(f"💧 Estimated Water Needed: **{total_water:.2f} mm** for {area} acres")

# -------------------- INSURANCE TAB --------------------
with tab4:
    st.subheader(translate("Insurance Risk Predictor"))
    crop = st.selectbox("🌾 Crop", insurance_crop_encoder.classes_, key="insurance_crop")
    soil = st.selectbox(translate("Soil Type"), insurance_soil_encoder.classes_, key="insurance_soil")

    if st.button("🧠 Predict Risk Level", key="predict_insurance"):
        encoded_crop = insurance_crop_encoder.transform([crop])[0]
        encoded_soil = insurance_soil_encoder.transform([soil])[0]
        input_df = pd.DataFrame([[encoded_crop, encoded_soil]], columns=["Crop", "Soil_Type"])
        prediction = insurance_model.predict(input_df)[0]
        st.success(f"📉 Predicted Insurance Risk Level: **{prediction}**")

# -------------------- Footer --------------------
st.markdown("---")
st.markdown("<center>Made with 💚 by <b>Naveetha Thaslim</b> | Yield Max © 2025</center>", unsafe_allow_html=True)
