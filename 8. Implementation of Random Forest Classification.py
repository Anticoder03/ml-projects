import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

df = pd.DataFrame({
    "Study_Hours": [
        1, 2, 2, 3, 3, 4, 4, 5, 6, 7,
        7, 8, 9, 9, 10, 5, 6, 8, 2, 10
    ],

    "Attendance": [
        40, 50, 60, 45, 70, 55, 80, 65, 75, 60,
        85, 70, 80, 95, 90, 90, 40, 95, 85, 60
    ],

    "Pass": [
        0, 0, 0, 0, 0, 0, 1, 0, 1, 1,
        1, 1, 1, 1, 1, 1, 0, 1, 0, 1
    ]
})

X = df[["Study_Hours", "Attendance"]]

y = df["Pass"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create Model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))

print("Confusion matrix:\n", confusion_matrix(y_test, pred))

print(classification_report(y_test, pred, zero_division=0))

# Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values()

importance.plot(
    kind="barh",
    title="Feature Importance"
)

plt.tight_layout()

plt.show()

# Predict New Student
new_student = pd.DataFrame({
    "Study_Hours": [6],
    "Attendance": [80]
})

print("Prediction:", model.predict(new_student)[0])