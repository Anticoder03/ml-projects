import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

df = pd.DataFrame({
    "Study_Hours": [
        1, 2, 2.5, 3, 3.5, 4, 4.5, 5,
        6, 7, 8, 9, 10, 11, 12
    ],

    "Pass": [
        0, 0, 0, 0, 0, 0, 1, 0,
        1, 1, 1, 1, 1, 1, 1
    ]
})

X = df[["Study_Hours"]]

y = df["Pass"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create Model
model = LogisticRegression()

model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))

print("Confusion matrix:\n", confusion_matrix(y_test, pred))

print(classification_report(y_test, pred, zero_division=0))

# Predict New Student
new_student = pd.DataFrame({
    "Study_Hours": [6]
})

print("Pass probability:", model.predict_proba(new_student)[0][1])

print("Predicted class:", model.predict(new_student)[0])