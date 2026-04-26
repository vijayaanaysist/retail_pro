import pandas as pd

# -----------------------------
# CUSTOMER PREPROCESSING
# -----------------------------
def preprocess_customers(df):
    df = df.copy()
    df.columns = df.columns.str.strip()

    # -------------------------
    # Case 1: Telco dataset
    # -------------------------
    if 'tenure' in df.columns:
        df = df[['tenure', 'MonthlyCharges', 'Churn']].copy()
        df.columns = ['last_purchase_days', 'purchase_amount', 'churn']

        # 🔥 FIX: Clean churn properly
        df['churn'] = df['churn'].astype(str).str.strip().str.lower()
        df['churn'] = df['churn'].map({'yes': 1, 'no': 0})

    # -------------------------
    # Case 2: Superstore dataset
    # -------------------------
    elif 'Customer ID' in df.columns:
        df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True, errors='coerce')

        # Remove invalid dates
        df = df.dropna(subset=['Order Date'])

        df = df.groupby('Customer ID').agg({
            'Sales': 'sum',
            'Order Date': 'max'
        }).reset_index()

        df.columns = ['customer_id', 'purchase_amount', 'last_purchase_date']

        today = pd.to_datetime("today")
        df['last_purchase_days'] = (today - df['last_purchase_date']).dt.days

        # 🔥 Business rule for churn
        df['churn'] = (df['last_purchase_days'] > 60).astype(int)

    else:
        raise ValueError("Unknown dataset format")

    # -------------------------
    # FINAL CLEANING (VERY IMPORTANT)
    # -------------------------
    df = df[['purchase_amount', 'last_purchase_days', 'churn']]

    # Convert to numeric
    df['purchase_amount'] = pd.to_numeric(df['purchase_amount'], errors='coerce')
    df['last_purchase_days'] = pd.to_numeric(df['last_purchase_days'], errors='coerce')
    df['churn'] = pd.to_numeric(df['churn'], errors='coerce')

    # Remove invalid rows
    df = df.dropna()

    # Ensure correct types
    df['churn'] = df['churn'].astype(int)

    return df


# -----------------------------
# SALES PREPROCESSING
# -----------------------------
def preprocess_sales(df):
    df = df.copy()
    df.columns = df.columns.str.strip()

    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True, errors='coerce')

    # Remove invalid dates
    df = df.dropna(subset=['Order Date'])

    sales_df = df.groupby('Order Date')['Sales'].sum().reset_index()

    sales_df.columns = ['date', 'sales']

    # Ensure numeric
    sales_df['sales'] = pd.to_numeric(sales_df['sales'], errors='coerce')
    sales_df = sales_df.dropna()

    return sales_df