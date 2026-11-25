import pandas as pd
from sklearn.ensemble import RandomForestRegressor

data = {
    "Area": [1000, 1500, 2000, 1200, 1800],
    "Bedrooms": [2, 3, 4, 2, 3],
    "Built_Year": [2010, 2015, 2005, 2020, 2012],
    "Price": [2500000, 4000000, 5000000, 3000000, 4500000]
}

df = pd.DataFrame(data)

# Feature Engineering
df["House_Age"] = 2026 - df["Built_Year"]

df["Area_Per_Bedroom"] = df["Area"] / df["Bedrooms"]

# Feature Selection
X = df[["Area", "Bedrooms", "House_Age", "Area_Per_Bedroom"]]

y = df["Price"]

# Train Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print(importance)