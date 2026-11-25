import pandas as pd

data = {
    "Name": ["Amit", "Priya", "Rahul", "Neha", "Karan"],
    "Study_Hours": [2, 5, 3, 7, 4],
    "Attendance": [65, 90, 75, 95, 80],
    "Marks": [45, 85, 60, 92, 70]
}

df = pd.DataFrame(data)

print(df.head())

print("Shape:", df.shape)

df.info()

print(df.describe())

print("Missing values:\n", df.isnull().sum())

print("Average marks:", df["Marks"].mean())

print("Highest scorer:\n", df.loc[df["Marks"].idxmax()])

import pandas as pd

df = pd.read_csv("students.csv")

print(df.head())