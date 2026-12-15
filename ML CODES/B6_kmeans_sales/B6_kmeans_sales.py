# B6 - Clustering sales data: K-Means and hierarchical clustering

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering

# ============ CHANGE ONLY THIS PART FOR A NEW DATASET ============
FILE = "sales_data_sample.csv"   # your CSV file name
DROP = []                        # number columns to ignore, e.g. ["ORDERNUMBER"]
K = 3                            # clusters: pick where the elbow plot bends
# =================================================================

df = pd.read_csv(FILE, encoding="latin1")

# Use every number column automatically
X = df.select_dtypes(include="number").drop(columns=DROP).dropna()

# Remove columns with constant values
X = X.loc[:, X.nunique() > 1]

# Scale so columns with big numbers (like SALES) don't dominate the distance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
inertias = []

for k in range(1, 11):
    model = KMeans(
        n_clusters=k, random_state=42, n_init=10
    )
    model.fit(X_scaled)
    inertias.append(model.inertia_)

plt.plot(range(1, 11), inertias, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

kmeans = KMeans(
    n_clusters=K, random_state=42, n_init=10
)
kmeans_labels = kmeans.fit_predict(X_scaled)

hierarchical = AgglomerativeClustering(n_clusters=K)
hierarchical_labels = hierarchical.fit_predict(X_scaled)

print("K-Means Labels:", kmeans_labels[:10])
print("Hierarchical Labels:", hierarchical_labels[:10])

# Sample output
#   (the elbow plot opens)
#   K-Means Labels: [1 2 1 1 1 1 1 1 1 0]
#   Hierarchical Labels: [1 1 0 0 0 0 0 0 0 1]
#
# Output explained:
# - Elbow plot: inertia (the total squared distance from each row to its
#   cluster center) falls as K grows. It drops steeply up to about K = 3 or 4
#   and then flattens, so K = 3 is a reasonable choice.
# - Labels: the cluster number (0, 1 or 2) given to each of the first 10 rows.
# - Cluster numbers are only names: K-Means cluster 1 and hierarchical
#   cluster 1 are not the same group. Compare which rows end up together,
#   not the numbers themselves.
#
# Theory
# - Clustering is unsupervised learning: there is no target column, the
#   algorithm groups rows that are similar to each other.
# - K-Means:
#   1. Pick K starting centers (scikit-learn uses k-means++, which spreads
#      them out).
#   2. Assign every row to its nearest center.
#   3. Move each center to the mean of the rows assigned to it.
#   4. Repeat steps 2 and 3 until the assignments stop changing.
#   It minimizes inertia, the within-cluster sum of squares (WCSS).
#   n_init=10 runs it 10 times from different starts and keeps the best.
# - Elbow method: plot inertia for K = 1 .. 10 and pick the K where the
#   curve stops dropping sharply (the "elbow").
# - Hierarchical (agglomerative) clustering: start with every row as its
#   own cluster and keep merging the two closest clusters until K are left.
#   scikit-learn uses Ward linkage by default, which merges the pair that
#   increases the within-cluster variance the least. The full history of
#   merges can be drawn as a tree called a dendrogram.
#
# Time complexity (n rows, d features, K clusters, i iterations)
# - K-Means: O(n * K * d * i) per run. The elbow loop repeats this for
#   K = 1 .. 10, with 10 runs each.
# - Hierarchical: O(n^3) for the basic algorithm, about O(n^2 log n) for
#   optimized versions.
#
# Space complexity
# - K-Means: O(n * d + K * d) for the data and the centers.
# - Hierarchical: O(n^2) for the distances between every pair of rows.
