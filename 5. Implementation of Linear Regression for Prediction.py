import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_absolute_error, r2_score

df = pd.DataFrame({
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Marks": [20, 25, 35, 40, 50, 55, 65, 70, 80, 90]
})

X = df[["Study_Hours"]]

y = df["Marks"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Model
model = LinearRegression()

model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

print("Intercept:", model.intercept_)

print("Slope:", model.coef_[0])

print("MAE:", mean_absolute_error(y_test, predictions))

print("R2:", r2_score(y_test, predictions))

# Predict New Student Marks
new_student = pd.DataFrame({
    "Study_Hours": [7.5]
})

print("Predicted marks:", model.predict(new_student)[0])

# Visualization
plt.scatter(df["Study_Hours"], df["Marks"], label="Observed")

plt.plot(
    df["Study_Hours"],
    model.predict(X),
    label="Regression line"
)

plt.xlabel("Study Hours")
plt.ylabel("Marks")

plt.legend()

plt.show()