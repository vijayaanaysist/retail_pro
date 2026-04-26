from src.data_loader import load_data
from src.preprocessing import preprocess_customers, preprocess_sales
from src.churn_model import train_churn_model
from src.forecast_model import train_forecast_model

# Load data
sales, customers, reviews = load_data()

print("Sales Columns:", sales.columns)
print("Customer Columns:", customers.columns)

# Preprocess
cust = preprocess_customers(customers)
sales_clean = preprocess_sales(sales)

# Train models
train_churn_model(cust)
train_forecast_model(sales_clean)

print("🎉 Pipeline executed successfully")