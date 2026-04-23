import pandas as pd
from sklearn.ensemble import IsolationForest

def get_results():
    df = pd.read_csv("data.csv")

    # Feature Engineering
    df["electricity_ratio"] = df["electricity"] / df["turnover"]
    df["employee_ratio"] = df["employees"] / df["turnover"]

    # 🔥 FIX: move inside function
    industry_avg = df.groupby("industry")[["electricity_ratio", "employee_ratio"]].mean()

    features = df[["electricity_ratio", "employee_ratio"]]

    model = IsolationForest(contamination=0.4, random_state=42)

    df["anomaly"] = model.fit_predict(features)
    df["risk_score"] = model.decision_function(features)

    df["status"] = df["anomaly"].apply(
        lambda x: "Suspicious" if x == -1 else "Normal"
    )

    # Explanation
    def explain(row):
        if row["status"] == "Normal":
            return "No anomaly detected"

        avg = industry_avg.loc[row["industry"]]
        reasons = []

        if row["electricity_ratio"] > avg["electricity_ratio"]:
            reasons.append("Electricity higher than industry")

        if row["employee_ratio"] > avg["employee_ratio"]:
            reasons.append("Employees higher than industry")

        return ", ".join(reasons)

    df["reason"] = df.apply(explain, axis=1)

    return df[[
        "business_id",
        "industry",
        "turnover",
        "electricity",
        "risk_score",
        "status",
        "reason"
    ]].to_dict(orient="records")