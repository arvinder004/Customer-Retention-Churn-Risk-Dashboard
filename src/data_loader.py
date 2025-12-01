import pandas as pd
import numpy as np

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

def load_and_clean_data():
    """
    Loads data from source, cleans numeric columns and encodes target
    Returns: Raw DataFrame (for EDA/Dashboards) and Processed DataFrame (for Training)
    """

    df = pd.read_csv(DATA_URL)

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].apply(lambda x:1 if x == 'Yes' else 0)

    return df

def prepare_features(df):
    """
    Prepares X and Y for Training/Inference
    Performs One-Hot Encoding
    """
    if 'Churn' not in df.columns:
        raise ValueError("Column 'Churn' not found in dataset")
    
    y = df['Churn'] 
    x = df.drop(['customerID', 'Churn'], axis = 1)
    
    x_encoded = pd.get_dummies(x, drop_first=True)

    return x_encoded, y