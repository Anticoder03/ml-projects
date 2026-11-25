import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

from sklearn.preprocessing import StandardScaler

df = pd.DataFrame({
    "Annual_Income": [
        15, 18, 20, 22, 25, 45, 48, 50,
        52, 55, 80, 85, 90, 95, 100
    ],

    "Spending_Score": [
        20, 25, 18, 30, 22, 50, 55, 48,
        60, 52, 80, 85, 78, 90, 88
    ]
})

X = df[["Annual_Income", "Spending_Score"]]

# Feature Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Create K-Means Model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

print(df)

# Get Cluster Centers
centers = scaler.inverse_transform(kmeans.cluster_centers_)

# Visualization
plt.scatter(
    df["Annual_Income"],
    df["Spending_Score"],
    c=df["Cluster"]
)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    s=200,
    label="Centroids"
)

plt.xlabel("Annual Income")

plt.ylabel("Spending Score")

plt.title("Customer Segmentation Using K-Means")

plt.legend()

plt.show()

# Predict New Customer
new_customer = pd.DataFrame({
    "Annual_Income": [50],
    "Spending_Score": [55]
})

print(
    "Cluster:",
    kmeans.predict(scaler.transform(new_customer))[0]
)