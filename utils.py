# utils.py
import pandas as pd
import requests
from twilio.rest import Client
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# === Seed & Fertilizer Cost Estimation ===
cost_df = pd.read_csv("dt/seed_fertilizer_cost.csv")

def estimate_cost(crop, fertilizer, area):
    """Estimate total cost based on crop, fertilizer, and area."""
    row = cost_df[(cost_df['Crop'] == crop) & (cost_df['Fertilizer'] == fertilizer)]
    if not row.empty:
        seed_cost = row['Seed_Cost'].values[0] * area
        fert_cost = row['Fertilizer_Cost'].values[0] * area
        return seed_cost + fert_cost
    return 0


# === SMS / WhatsApp Alert ===
def send_whatsapp(msg, to_number):
    """Send WhatsApp alert via Twilio."""
    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    from_whatsapp = os.getenv("TWILIO_WHATSAPP_NUMBER", "whatsapp:+14155238886")

    if not account_sid or not auth_token:
        print("⚠️ Twilio credentials missing! Please check your .env file.")
        return

    client = Client(account_sid, auth_token)

    to_whatsapp = f"whatsapp:{to_number}"
    try:
        client.messages.create(
            body=msg,
            from_=from_whatsapp,
            to=to_whatsapp
        )
        print("✅ WhatsApp message sent successfully!")
    except Exception as e:
        print("⚠️ Failed to send WhatsApp message:", e)


# === Weather API ===
def get_weather(city):
    """Fetch current weather for a given city."""
    API_KEY = os.getenv("OPENWEATHER_API_KEY")
    if not API_KEY:
        print("⚠️ Weather API key missing! Please check your .env file.")
        return None

    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print("⚠️ Weather API Error:", e)
        return None
