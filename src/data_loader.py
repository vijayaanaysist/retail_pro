import pandas as pd

def load_data():
    sales = pd.read_csv(r"C:\\Users\\Prem\OneDrive\\Desktop\\viji data\\super_store1.csv", encoding="latin1")
    customers = pd.read_csv(r"C:\\Users\\Prem\\Downloads\\Customer-Churn.csv")
    reviews = pd.read_csv(r"C:\\Users\\Prem\\Downloads\\amazon_reviews.csv")
    return  sales,customers, reviews