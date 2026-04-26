import pandas as pd
from prophet import Prophet

def train_forecast_model(sales_df):

    # Rename columns for Prophet
    df = sales_df.rename(columns={'date': 'ds', 'sales': 'y'})

    # Create model
    model = Prophet()
    model.fit(df)

    # Future dates
    future = model.make_future_dataframe(periods=30)

    # Forecast
    forecast = model.predict(future)

    # 🔥 SAVE FILE (IMPORTANT)
    forecast[['ds', 'yhat']].to_csv("forecast.csv", index=False)

    print("✅ Forecast model trained")

    return model