# customer_segmentation.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Step 1: Create or Load Dataset
print("📥 Creating sample customer dataset...")
data = {
    'CustomerID': range(1, 11),
    'Annual_Income_k$': [15, 16, 17, 18, 19, 20, 70, 72, 75, 80],
    'Spending_Score': [39, 81, 6, 77, 40, 76, 6, 94, 3, 72]
}
df = pd.DataFrame(data)
print(df.head())

# Step 2: Normalize the features
print("\n🧼 Normalizing data...")
scaler = StandardScaler()
X = scaler.fit_transform(df[['Annual_Income_k$', 'Spending_Score']])

# Step 3: Apply K-Means Clustering
print("🔍 Running K-Means clustering...")
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# Optional: Evaluate with Silhouette Score
sil_score = silhouette_score(X, df['Cluster'])
print(f"\n📈 Silhouette Score: {sil_score:.3f}")

# Step 4: Visualize Clusters
print("📊 Visualizing clusters...")
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x='Annual_Income_k$', y='Spending_Score',
    hue='Cluster', palette='Set2', data=df, s=100
)
plt.scatter(
    scaler.inverse_transform(kmeans.cluster_centers_)[:, 0],
    scaler.inverse_transform(kmeans.cluster_centers_)[:, 1],
    color='black', label='Centroids', marker='X', s=200
)
plt.title("Customer Segments Based on Income and Spending")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()