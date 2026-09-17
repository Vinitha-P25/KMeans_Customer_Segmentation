import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/customers.csv")

print("===== CUSTOMER DATASET =====")
print(df)


# ==========================================
# 2. SELECT FEATURES
# ==========================================

X = df[["Annual_Income", "Spending_Score"]]


# ==========================================
# 3. SCALE THE DATA
# ==========================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ==========================================
# 4. ELBOW METHOD
# ==========================================

inertia = []

for k in range(1, 11):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)


print("\n===== ELBOW METHOD RESULTS =====")

for k, value in zip(range(1, 11), inertia):
    print(f"K = {k} | Inertia = {value:.2f}")


plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    inertia,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")

plt.grid(True)
plt.show()


# ==========================================
# 5. CREATE FINAL K-MEANS MODEL
# ==========================================

kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)


# ==========================================
# 6. TRAIN MODEL AND ASSIGN CLUSTERS
# ==========================================

df["Cluster"] = kmeans.fit_predict(X_scaled)

# Assign meaningful names to clusters
segment_names = {
    0: "Budget Customers",
    1: "High-Value Customers"
}

df["Customer_Segment"] = df["Cluster"].map(segment_names)

# ==========================================
# 7. CUSTOMER SEGMENT SUMMARY
# ==========================================

cluster_summary = df.groupby("Cluster").agg(
    Customer_Count=("Customer_ID", "count"),
    Average_Income=("Annual_Income", "mean"),
    Average_Spending_Score=("Spending_Score", "mean")
)

print("\n===== CUSTOMER SEGMENT SUMMARY =====")
print(cluster_summary.round(2))


# ==========================================
# 8. VISUALIZE CUSTOMER SEGMENTS
# ==========================================

plt.figure(figsize=(10, 6))

plt.scatter(
    df["Annual_Income"],
    df["Spending_Score"],
    c=df["Cluster"],
    s=100
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using K-Means")

plt.grid(True)
plt.show()


# ==========================================
# 9. SAVE CLUSTERED DATA
# ==========================================

df.to_csv(
    "data/customers_clustered.csv",
    index=False
)

print("\n===== SUCCESS =====")
print("Clustered customer data saved to data/customers_clustered.csv")

# ==========================================
# PCA - Dimensionality Reduction
# ==========================================

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

print("Explained variance ratio:")
print(pca.explained_variance_ratio_)

print("Total explained variance:")
print(pca.explained_variance_ratio_.sum())

# ==========================================
# PCA Visualization
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=kmeans.labels_
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("K-Means Clusters using PCA")

plt.show()

# ==========================================
# OUTLIER DETECTION USING IQR
# ==========================================

for column in ["Annual_Income", "Spending_Score"]:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_bound) |
        (df[column] > upper_bound)
    ]

    print(f"\n===== {column} OUTLIERS =====")
    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)

    print("\nPotential Outliers:")
    print(outliers)