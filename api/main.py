from fastapi import FastAPI
import joblib
import requests
from textblob import TextBlob
import pandas as pd

app = FastAPI()

# Load models
churn_model = joblib.load("models/churn_model.pkl")
forecast_model = joblib.load("models/forecast_model.pkl")

# -------------------------
# 🔹 1. CHURN PREDICTION
# -------------------------
@app.post("/predict/churn")
def predict_churn(data: dict):
    prediction = churn_model.predict([[
        data['purchase_amount'],
        data['last_purchase_days']
    ]])
    return {"churn": int(prediction[0])}


# -------------------------
# 🔹 2. SALES FORECAST
# -------------------------
@app.get("/forecast")
def forecast():
    future = forecast_model.make_future_dataframe(periods=7)
    forecast = forecast_model.predict(future)

    return forecast[['ds', 'yhat']].tail(7).to_dict()


# -------------------------
# 🔹 3. SENTIMENT ANALYSIS
# -------------------------
@app.post("/sentiment")
def sentiment(data: dict):
    score = TextBlob(data['text']).sentiment.polarity
    return {"sentiment": score}


# -------------------------
# 🔹 4. REAL-TIME API DATA
# -------------------------
@app.get("/live-sales")
def live_sales():
    data = requests.get("https://fakestoreapi.com/carts").json()
    return data


# -------------------------
# 🔹 5. COMBINED KPI API
# -------------------------
@app.get("/dashboard")
def dashboard():
    sales = 50000  # mock
    churn_rate = 0.2

    return {
        "total_sales": sales,
        "churn_rate": churn_rate,
        "forecast_next_week": 60000
    }