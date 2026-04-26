import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Retail AI Dashboard", layout="wide")

st.title("🛒 Retail AI Analytics Dashboard")

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")

model = load_model()

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("Navigation")
option = st.sidebar.radio("Go to", ["Churn Prediction", "Sales Forecast"])

# =============================
# CHURN PREDICTION
# =============================
if option == "Churn Prediction":

    st.header("📊 Customer Churn Prediction")

    col1, col2 = st.columns(2)

    with col1:
        purchase = st.number_input("💰 Purchase Amount", min_value=0.0, value=500.0)

    with col2:
        days = st.number_input("📅 Last Purchase Days", min_value=0, value=30)

    if st.button("Predict Churn"):

        input_data = pd.DataFrame({
            'purchase_amount': [purchase],
            'last_purchase_days': [days]
        })

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            st.error(f"⚠️ Customer likely to CHURN (Probability: {probability:.2f})")
        else:
            st.success(f"✅ Customer likely to STAY (Probability: {1 - probability:.2f})")

# =============================
# SALES FORECAST
# =============================
elif option == "Sales Forecast":

    st.header("📈 Sales Forecast")

    try:
        forecast = pd.read_csv("forecast.csv")

        # Convert date
        forecast['ds'] = pd.to_datetime(forecast['ds'])

        st.subheader("Forecast Data")
        st.dataframe(forecast.tail())

        st.subheader("Sales Forecast Chart")

        st.line_chart(
            forecast.set_index('ds')[['yhat']]
        )

    except FileNotFoundError:
        st.warning("⚠️ forecast.csv not found. Run forecast model first.")

# =============================
# FOOTER
# =============================
st.markdown("---")
st.markdown("💡 Built with Streamlit | AI Retail Project")