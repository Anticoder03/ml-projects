import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = {
    "Student": ["Amit", "Priya", "Rahul", "Neha",
                "Karan", "Riya", "Jay", "Anjali"],

    "Study_Hours": [2, 5, 3, 7, 4, 8, 1, 6],

    "Attendance": [60, 90, 70, 95, 80, 98, 50, 85],

    "Marks": [40, 82, 55, 92, 68, 96, 30, 85]
}

df = pd.DataFrame(data)

print(df.describe())

print(df.isnull().sum())

# Bar Chart
plt.figure(figsize=(8, 4))

plt.bar(df["Student"], df["Marks"])

plt.xlabel("Student")
plt.ylabel("Marks")

plt.title("Student Examination Marks")

plt.tight_layout()
plt.show()

# Scatter Plot
plt.figure(figsize=(7, 4))

sns.scatterplot(data=df, x="Study_Hours", y="Marks")

plt.title("Study Hours vs Marks")

plt.tight_layout()
plt.show()

# Heatmap
sns.heatmap(
    df[["Study_Hours", "Attendance", "Marks"]].corr(),
    annot=True,
    vmin=-1,
    vmax=1,
    cmap="coolwarm"
)

plt.title("Feature Correlation")

plt.tight_layout()
plt.show()


