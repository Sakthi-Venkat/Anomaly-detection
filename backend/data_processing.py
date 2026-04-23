import pandas as pd

def load_and_merge():
    gst = pd.read_csv("gst.csv")
    electricity = pd.read_csv("electricity.csv")
    employees = pd.read_csv("employees.csv")

    # Merge datasets (change column name if needed)
    df = gst.merge(electricity, on="business_id")
    df = df.merge(employees, on="business_id")

    return df


def clean_data(df):
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)

    df["turnover"] = df["turnover"].astype(float)
    df["electricity"] = df["electricity"].astype(float)
    df["employees"] = df["employees"].astype(int)

    return df


def create_features(df):
    df["electricity_ratio"] = df["electricity"] / df["turnover"]
    df["employee_ratio"] = df["employees"] / df["turnover"]

    return df