import pandas as pd
import numpy as np

data = {
    "Customer": ["A", "B", "C", "C", "D"],
    "Age": [25, np.nan, 40, 40, 150],
    "Monthly_Charges": [500, 700, np.nan, np.nan, 900],
    "Contract": ["Monthly", "Yearly", "Monthly", "Monthly", "Yearly"],
    "Churn": ["Yes", "No", "Yes", "Yes", "No"]
}

df = pd.DataFrame(data)

print("Missing values:\n", df.isnull().sum())

df = df.drop_duplicates()

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Monthly_Charges"] = df["Monthly_Charges"].fillna(
    df["Monthly_Charges"].median()
)

# Remove invalid age values
df = df[df["Age"].between(18, 100)]

# Encode categorical values
df["Contract"] = df["Contract"].map({
    "Monthly": 0,
    "Yearly": 1
})

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print(df)


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

df[["Age", "Monthly_Charges"]] = scaler.fit_transform(
    df[["Age", "Monthly_Charges"]]
)

print(df)

