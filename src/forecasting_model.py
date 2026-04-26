from prophet import Prophet
import joblib

def train_forecast_model(df):
    df = df.rename(columns={'date': 'ds', 'sales': 'y'})

    model = Prophet()
    model.fit(df)

    joblib.dump(model, "models/forecast_model.pkl")
    return model