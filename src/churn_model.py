from sklearn.ensemble import RandomForestClassifier
import joblib

def train_churn_model(df):
    X = df[['purchase_amount', 'last_purchase_days']]
    y = df['churn']

    model = RandomForestClassifier()
    model.fit(X, y)

    joblib.dump(model, "churn_model.pkl")

    print("✅ Churn model trained")