# BEMM466-Business-Project---Qian-Li-
My repository for my dissertation project 
# Data Importing ============================================================================================
import datetime as dt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
import warnings
from tabulate import tabulate
from mpl_toolkits.mplot3d import Axes3D
from plotly.offline import iplot, init_notebook_mode
from scipy import stats
from sklearn.cluster import KMeans, AgglomerativeClustering

from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from yellowbrick.cluster import KElbowVisualizer
sns.set_style("whitegrid")
warnings.filterwarnings('ignore')


data_2009= pd.read_csv('2009-2010.csv', header=0)
data_2010= pd.read_csv('2010-2011.csv', header=0)
data = pd.concat([data_2009, data_2010])

data.head()
data.shape
print('Total no of unique elements in each predictor')
print('------------------------------------------------')
for i in data.columns:
    print(tabulate([[i, data[i].nunique()]], headers=['Predictor', 'Unique Elements'], tablefmt='grid'))
data.info()
data.isnull().sum()
# Data Cleaning ================================================================================================
## Convert date column 
data['InvoiceDate'] = pd.to_datetime(data['InvoiceDate'], errors='coerce', format='%d/%m/%Y')

data.head()
data_min = data['InvoiceDate'].min()
data_max = data['InvoiceDate'].max()
print(data_min)
print(data_max)
data.isnull().sum()
## Initial data audit

print("Duplicate rows:", data.duplicated().sum())
data = data.drop_duplicates()
print(data.describe(include="all"))
## Customer ID
data = data[data["Customer ID"].notna()].copy()

data["Customer ID"] = data["Customer ID"].astype(int)

print(data.shape)
print(data.isnull().sum())
## Remove cancellations, returns and invalid transactions 
# Remove cancelled invoices (in the dataset begin with 'C')
data = data[~data["Invoice"].astype(str).str.startswith("C")]

# Remove zero/negative quantities and prices
data = data[(data["Quantity"] > 0) & (data["Price"] > 0)].copy()

print(data.shape)
# Keep only United Kingdom customers
data_uk = data[data["Country"] == "United Kingdom"].copy()

print(data_uk.shape)
print(data_uk["Country"].value_counts().head())
# Use UK-only for RFM analysis
df = data_uk.copy()   
df.shape
df.head()
# RFM Analysis ===============================================================================================
df["Amount"] = df["Quantity"] * df["Price"]

print(df[["Quantity", "Price", "Amount"]].head())
# Snapshot date = one day after the most recent transaction
snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

print("Snapshot date:", snapshot_date)
rfm = df.groupby("Customer ID").agg({
    "InvoiceDate": lambda x: (snapshot_date - x.max()).days,   # Recency
    "Invoice": "nunique",                                    # Frequency
    "Amount": "sum"                                            # Monetary
}).reset_index()

rfm.columns = ["Customer ID", "Recency", "Frequency", "Monetary"]

print(rfm.head())
print(rfm.shape)
print(rfm.describe())

# Check for impossible values
print("Customers with Recency <= 0:", (rfm["Recency"] <= 0).sum())
print("Customers with Frequency <= 0:", (rfm["Frequency"] <= 0).sum())
print("Customers with Monetary <= 0:", (rfm["Monetary"] <= 0).sum())
## RFM plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.histplot(rfm["Recency"], kde=True, ax=axes[0])
axes[0].set_title("Recency Distribution")

sns.histplot(rfm["Frequency"], kde=True, ax=axes[1])
axes[1].set_title("Frequency Distribution")

sns.histplot(rfm["Monetary"], kde=True, ax=axes[2])
axes[2].set_title("Monetary Distribution")

plt.tight_layout()
plt.show()
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.boxplot(x=rfm["Recency"], ax=axes[0])
axes[0].set_title("Recency Boxplot")

sns.boxplot(x=rfm["Frequency"], ax=axes[1])
axes[1].set_title("Frequency Boxplot")

sns.boxplot(x=rfm["Monetary"], ax=axes[2])
axes[2].set_title("Monetary Boxplot")

plt.tight_layout()
plt.show()
# Calculate quartiles
quantiles = rfm[["Recency", "Frequency", "Monetary"]].quantile([0.25, 0.50, 0.75]).to_dict()

def r_score(x, p, qdict):
    # lower recency is better
    if x <= qdict[p][0.25]:
        return 4
    elif x <= qdict[p][0.50]:
        return 3
    elif x <= qdict[p][0.75]:
        return 2
    else:
        return 1

def fm_score(x, p, qdict):
    # higher frequency/monetary is better
    if x <= qdict[p][0.25]:
        return 1
    elif x <= qdict[p][0.50]:
        return 2
    elif x <= qdict[p][0.75]:
        return 3
    else:
        return 4

rfm["R"] = rfm["Recency"].apply(r_score, args=("Recency", quantiles))
rfm["F"] = rfm["Frequency"].apply(fm_score, args=("Frequency", quantiles))
rfm["M"] = rfm["Monetary"].apply(fm_score, args=("Monetary", quantiles))

rfm["RFM_Score"] = rfm["R"] + rfm["F"] + rfm["M"]
rfm["RFM_Group"] = rfm["R"].astype(str) + rfm["F"].astype(str) + rfm["M"].astype(str)

rfm.head()
rfm["Loyalty_Level"] = pd.qcut(
    rfm["RFM_Score"],
    q=4,
    labels=["Bronze", "Silver", "Gold", "Platinum"]
)

print(rfm["Loyalty_Level"].value_counts())
## Prepare RFM for K-means ====================================================================================
rfm_model = rfm[["Recency", "Frequency", "Monetary"]].copy()

# Log transform to reduce skewness
rfm_log = np.log1p(rfm_model)

print(rfm_log.describe())
### Standardize the variables 
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_log)

rfm_scaled = pd.DataFrame(rfm_scaled, columns=["Recency", "Frequency", "Monetary"], index=rfm.index)

print(rfm_scaled.head())
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.histplot(rfm_log["Recency"], kde=True, ax=axes[0])
axes[0].set_title("Log-Transformed Recency")

sns.histplot(rfm_log["Frequency"], kde=True, ax=axes[1])
axes[1].set_title("Log-Transformed Frequency")

sns.histplot(rfm_log["Monetary"], kde=True, ax=axes[2])
axes[2].set_title("Log-Transformed Monetary")

plt.tight_layout()
plt.show()
rfm_summary = rfm[["Recency", "Frequency", "Monetary"]].agg(["mean", "median", "min", "max", "std"]).T
rfm_summary.head()
# Clustering analysis ===================================================================================
# Use scaled, transformed RFM features for clustering
X = rfm_scaled.copy()

print(X.head())
print(X.shape)
## Evaluation function
def evaluate_clustering(X, labels):
    """
    Compute clustering quality metrics.
    """
    results = {}
    results["n_clusters"] = len(np.unique(labels))
    
    # Silhouette score requires at least 2 clusters
    if len(np.unique(labels)) > 1:
        results["silhouette"] = silhouette_score(X, labels)
        results["calinski_harabasz"] = calinski_harabasz_score(X, labels)
        results["davies_bouldin"] = davies_bouldin_score(X, labels)
    else:
        results["silhouette"] = np.nan
        results["calinski_harabasz"] = np.nan
        results["davies_bouldin"] = np.nan
        
    return results
# K-means analysis ==================================================================================
### Test multiple values of K
kmeans_results = []

for k in range(2, 11):
    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=20,
        max_iter=1000,
        random_state=42
    )
    
    labels = kmeans.fit_predict(X)
    
    result = evaluate_clustering(X, labels)
    result["method"] = "KMeans"
    result["k"] = k
    result["inertia"] = kmeans.inertia_
    
    kmeans_results.append(result)

kmeans_results_df = pd.DataFrame(kmeans_results)
print(kmeans_results_df)
#### Elbow plot for k-means
plt.figure(figsize=(8, 5))
plt.plot(kmeans_results_df["k"], kmeans_results_df["inertia"], marker="o")
plt.title("K-Means Elbow Plot")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (WCSS)")
plt.show()
#### Validation metric plot for k-means
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(kmeans_results_df["k"], kmeans_results_df["silhouette"], marker="o")
axes[0].set_title("K-Means Silhouette Score")
axes[0].set_xlabel("k")
axes[0].set_ylabel("Silhouette")

axes[1].plot(kmeans_results_df["k"], kmeans_results_df["calinski_harabasz"], marker="o")
axes[1].set_title("K-Means Calinski-Harabasz Index")
axes[1].set_xlabel("k")
axes[1].set_ylabel("CH Index")

axes[2].plot(kmeans_results_df["k"], kmeans_results_df["davies_bouldin"], marker="o")
axes[2].set_title("K-Means Davies-Bouldin Index")
axes[2].set_xlabel("k")
axes[2].set_ylabel("DB Index")

plt.tight_layout()
plt.show()
#### Fit the final k-means model
kmeans_final = KMeans(
    n_clusters=4,
    init="k-means++",
    n_init=20,
    max_iter=1000,
    random_state=42
)

rfm["KMeans_Cluster"] = kmeans_final.fit_predict(X)
kmeans_profile = rfm.groupby("KMeans_Cluster")[["Recency", "Frequency", "Monetary"]].agg(["mean", "median", "count"])
print(kmeans_profile)
# Hierarchical clustering analysis ==========================================================
linked = linkage(X, method="ward")

#Ward’s method minimizes within-cluster variance, so it fits well with continuous scaled RFM variables.
### Plot dendrogram
plt.figure(figsize=(14, 6))
dendrogram(
    linked,
    truncate_mode="lastp",
    p=30,
    leaf_rotation=90,
    leaf_font_size=10,
    show_contracted=True
)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Cluster Size")
plt.ylabel("Distance")
plt.show()
### Test multiple cluster numbers for hierarchical clustering
hier_results = []

for k in range(2, 11):
    hier = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )
    
    labels = hier.fit_predict(X)
    
    result = evaluate_clustering(X, labels)
    result["method"] = "Hierarchical"
    result["k"] = k
    result["inertia"] = np.nan  # not available in the same way
    
    hier_results.append(result)

hier_results_df = pd.DataFrame(hier_results)
print(hier_results_df)
### Validation metric plots for hierarchical clustering
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(hier_results_df["k"], hier_results_df["silhouette"], marker="o", color="blue")
axes[0].set_title("Hierarchical Silhouette Score")
axes[0].set_xlabel("k")
axes[0].set_ylabel("Silhouette")

axes[1].plot(hier_results_df["k"], hier_results_df["calinski_harabasz"], marker="o", color="green")
axes[1].set_title("Hierarchical Calinski-Harabasz Index")
axes[1].set_xlabel("k")
axes[1].set_ylabel("CH Index")

axes[2].plot(hier_results_df["k"], hier_results_df["davies_bouldin"], marker="o", color="red")
axes[2].set_title("Hierarchical Davies-Bouldin Index")
axes[2].set_xlabel("k")
axes[2].set_ylabel("DB Index")

plt.tight_layout()
plt.show()
### Fit final hierarchical model
hier_final = AgglomerativeClustering(
    n_clusters=4,
    linkage="ward"
)

rfm["Hierarchical_Cluster"] = hier_final.fit_predict(X)
hier_profile = rfm.groupby("Hierarchical_Cluster")[["Recency", "Frequency", "Monetary"]].agg(["mean", "median", "count"])
print(hier_profile)
# Compare K-means and hierarchical clustering quantitatively =========================================================
all_results = pd.concat([
    kmeans_results_df,
    hier_results_df
], ignore_index=True)

print(all_results)
comparison_table = all_results[["method", "k", "silhouette", "calinski_harabasz", "davies_bouldin"]]
print(comparison_table.sort_values(["silhouette"], ascending=False))

comparison_table = pd.DataFrame([
    {
        'Method': 'KMeans',
        'Silhouette': silhouette_score(X, rfm['KMeans_Cluster']),
        'Calinski_Harabasz': calinski_harabasz_score(X, rfm['KMeans_Cluster']),
        'Davies_Bouldin': davies_bouldin_score(X, rfm['KMeans_Cluster'])
    },
    {
        'Method': 'Hierarchical',
        'Silhouette': silhouette_score(X, rfm['Hierarchical_Cluster']),
        'Calinski_Harabasz': calinski_harabasz_score(X, rfm['Hierarchical_Cluster']),
        'Davies_Bouldin': davies_bouldin_score(X, rfm['Hierarchical_Cluster'])
    }
])

print(comparison_table)
best_kmeans = kmeans_results_df.loc[kmeans_results_df["silhouette"].idxmax()]
best_hier = hier_results_df.loc[hier_results_df["silhouette"].idxmax()]

best_models_summary = pd.DataFrame([best_kmeans, best_hier])
print(best_models_summary)
def cluster_profile_table(df, cluster_col):
    profile = df.groupby(cluster_col)[["Recency", "Frequency", "Monetary"]].agg(["mean", "median", "count"])
    return profile

print("K-Means Profile")
print(cluster_profile_table(rfm, "KMeans_Cluster"))

print("\nHierarchical Profile")
print(cluster_profile_table(rfm, "Hierarchical_Cluster"))
## Profile clusters for RQ1 and RQ3
def cluster_profile(df, cluster_col):
    profile = df.groupby(cluster_col)[['Recency', 'Frequency', 'Monetary']].agg(
        ['mean', 'median', 'count']
    )
    return profile

print("K-Means Cluster Profile")
print(cluster_profile(rfm, 'KMeans_Cluster'))

print("\nHierarchical Cluster Profile")
print(cluster_profile(rfm, 'Hierarchical_Cluster'))
## Compare cluster sizes 
print("K-Means Cluster Sizes")
print(rfm['KMeans_Cluster'].value_counts().sort_index())

print("\nHierarchical Cluster Sizes")
print(rfm['Hierarchical_Cluster'].value_counts().sort_index())
## Labels clusters for K & H 
# Example labels after inspecting profiles
kmeans_label_map = {
    0: 'The Hibernating (Lost)',
    1: 'The Champions (VIPs)',
    2: 'The Slipping (At-Risk)',
    3: 'The Rising Stars (Active/Low-Spend)'
}

hier_label_map = {
    0: 'The One-Offs (Inactive)',
    1: 'The Core Loyalists',
    2: 'The Elite (Ultra-VIPs)',
    3: 'The Legacy Spenders (Dormant)'
}

rfm['KMeans_Label'] = rfm['KMeans_Cluster'].map(kmeans_label_map)
rfm['Hierarchical_Label'] = rfm['Hierarchical_Cluster'].map(hier_label_map)

print(rfm[['Customer ID', 'KMeans_Cluster', 'KMeans_Label', 'Hierarchical_Cluster', 'Hierarchical_Label']].head())
## Compare interpretability systematically ==========================================================
def concise_profile(df, cluster_col):
    summary = df.groupby(cluster_col).agg({
        'Recency': ['mean', 'median'],
        'Frequency': ['mean', 'median'],
        'Monetary': ['mean', 'median'],
        'Customer ID': 'count'
    })
    summary.columns = [
        'Recency_Mean', 'Recency_Median',
        'Frequency_Mean', 'Frequency_Median',
        'Monetary_Mean', 'Monetary_Median',
        'Cluster_Size'
    ]
    return summary

kmeans_summary = concise_profile(rfm, 'KMeans_Cluster')
hier_summary = concise_profile(rfm, 'Hierarchical_Cluster')

print("K-Means Summary")
print(kmeans_summary)

print("\nHierarchical Summary")
print(hier_summary)
# PCA visualisation for K and H =======================================================================
from sklearn.decomposition import PCA

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)
plot_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
plot_df["KMeans"] = rfm["KMeans_Cluster"]
plot_df["Hierarchical"] = rfm["Hierarchical_Cluster"]
plt.figure(figsize=(7, 5))
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="KMeans", palette="Set2")
plt.title("K-Means Clusters (PCA Projection)")
plt.show()
plt.figure(figsize=(7, 5))
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="Hierarchical", palette="Set2")
plt.title("Hierarchical Clusters (PCA Projection)")
plt.show()
# K-means stability check =======================================================================
stability_results = []

for seed in [1, 7, 21, 42, 99]:
    kmeans = KMeans(
        n_clusters=4,
        init="k-means++",
        n_init=20,
        max_iter=1000,
        random_state=seed
    )
    labels = kmeans.fit_predict(X)
    
    result = evaluate_clustering(X, labels)
    result["seed"] = seed
    stability_results.append(result)

stability_df = pd.DataFrame(stability_results)
print(stability_df)
### Final comparison 
final_comparison = pd.DataFrame([
    {
        "Method": "KMeans",
        "Silhouette": silhouette_score(X, rfm["KMeans_Cluster"]),
        "Calinski_Harabasz": calinski_harabasz_score(X, rfm["KMeans_Cluster"]),
        "Davies_Bouldin": davies_bouldin_score(X, rfm["KMeans_Cluster"])
    },
    {
        "Method": "Hierarchical",
        "Silhouette": silhouette_score(X, rfm["Hierarchical_Cluster"]),
        "Calinski_Harabasz": calinski_harabasz_score(X, rfm["Hierarchical_Cluster"]),
        "Davies_Bouldin": davies_bouldin_score(X, rfm["Hierarchical_Cluster"])
    }
])

print(final_comparison.sort_values("Silhouette", ascending=False))
# Comparison code for K=2,3,4,5 
# ============================================================================================================
# Short comparison of K = 2, 3, 4, and 5
# For K-Means and Hierarchical Clustering
# ============================================================================================================

k_values = [2, 3, 4, 5]
short_comparison_results = []

for k in k_values:
    # -----------------------------
    # K-Means
    # -----------------------------
    kmeans_model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=20,
        max_iter=1000,
        random_state=42
    )
    kmeans_labels = kmeans_model.fit_predict(X)

    kmeans_eval = evaluate_clustering(X, kmeans_labels)
    kmeans_eval["method"] = "KMeans"
    kmeans_eval["k"] = k
    kmeans_eval["inertia"] = kmeans_model.inertia_

    short_comparison_results.append(kmeans_eval)

    # -----------------------------
    # Hierarchical Clustering
    # -----------------------------
    hier_model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )
    hier_labels = hier_model.fit_predict(X)

    hier_eval = evaluate_clustering(X, hier_labels)
    hier_eval["method"] = "Hierarchical"
    hier_eval["k"] = k
    hier_eval["inertia"] = np.nan  # not used for hierarchical clustering

    short_comparison_results.append(hier_eval)

# Convert to DataFrame
short_comparison_df = pd.DataFrame(short_comparison_results)

# Reorder columns for readability
short_comparison_df = short_comparison_df[
    ["method", "k", "silhouette", "calinski_harabasz", "davies_bouldin", "inertia"]
]

print("Short Comparison of K = 2, 3, 4, and 5")
print(short_comparison_df.sort_values(["method", "k"]).round(4))
## Rank comparison by quality 
# Higher silhouette is better
silhouette_ranking = short_comparison_df.sort_values(
    by="silhouette", ascending=False
).reset_index(drop=True)

print("Ranking by Silhouette Score")
print(silhouette_ranking[["method", "k", "silhouette", "calinski_harabasz", "davies_bouldin"]].round(4))
## Best and second-best k for each method ==================================================================

def rank_cluster_solutions(df_method):
    df_method = df_method.copy()

    # Rank each metric
    df_method["rank_silhouette"] = df_method["silhouette"].rank(ascending=False, method="min")
    df_method["rank_ch"] = df_method["calinski_harabasz"].rank(ascending=False, method="min")
    df_method["rank_db"] = df_method["davies_bouldin"].rank(ascending=True, method="min")

    # Total rank: lower is better
    df_method["total_rank"] = (
        df_method["rank_silhouette"] +
        df_method["rank_ch"] +
        df_method["rank_db"]
    )

    return df_method.sort_values(by=["total_rank", "silhouette"], ascending=[True, False]).reset_index(drop=True)

# Apply ranking for each method
kmeans_ranked = rank_cluster_solutions(
    short_comparison_df[short_comparison_df["method"] == "KMeans"]
)

hier_ranked = rank_cluster_solutions(
    short_comparison_df[short_comparison_df["method"] == "Hierarchical"]
)

# Extract best and second-best
best_kmeans = kmeans_ranked.iloc[0]
second_best_kmeans = kmeans_ranked.iloc[1]

best_hier = hier_ranked.iloc[0]
second_best_hier = hier_ranked.iloc[1]

print("===== K-MEANS RANKED SOLUTIONS =====")
print(kmeans_ranked[[
    "k", "silhouette", "calinski_harabasz", "davies_bouldin",
    "rank_silhouette", "rank_ch", "rank_db", "total_rank"
]].round(4))

print("\n===== HIERARCHICAL RANKED SOLUTIONS =====")
print(hier_ranked[[
    "k", "silhouette", "calinski_harabasz", "davies_bouldin",
    "rank_silhouette", "rank_ch", "rank_db", "total_rank"
]].round(4))

print("\n===== FINAL SUMMARY =====")
print("K-Means best k:")
print(best_kmeans[["k", "silhouette", "calinski_harabasz", "davies_bouldin", "total_rank"]].round(4))
print("\nK-Means second-best k:")
print(second_best_kmeans[["k", "silhouette", "calinski_harabasz", "davies_bouldin", "total_rank"]].round(4))

print("\nHierarchical best k:")
print(best_hier[["k", "silhouette", "calinski_harabasz", "davies_bouldin", "total_rank"]].round(4))
print("\nHierarchical second-best k:")
print(second_best_hier[["k", "silhouette", "calinski_harabasz", "davies_bouldin", "total_rank"]].round(4))
## Create cluster labels for each k
candidate_k = [2, 3, 4, 5]

# Make a clean copy so I do not overwrite the original rfm
rfm_compare = rfm.copy()

for k in candidate_k:
    # K-Means labels
    kmeans_model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=20,
        max_iter=1000,
        random_state=42
    )
    rfm_compare[f"KMeans_{k}"] = kmeans_model.fit_predict(X)

    # Hierarchical labels
    hier_model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )
    rfm_compare[f"Hierarchical_{k}"] = hier_model.fit_predict(X)

print("Cluster label columns created successfully:")
print([col for col in rfm_compare.columns if "KMeans_" in col or "Hierarchical_" in col])
## Cluster size for each K ============================================================================================
cluster_size_summary = []

for k in candidate_k:
    # K-Means sizes
    km_sizes = rfm_compare[f"KMeans_{k}"].value_counts().sort_index()
    for cluster_id, cluster_size in km_sizes.items():
        cluster_size_summary.append({
            "method": "KMeans",
            "k": k,
            "cluster": cluster_id,
            "size": cluster_size,
            "percent": round(cluster_size / len(rfm_compare) * 100, 2)
        })

    # Hierarchical sizes
    hc_sizes = rfm_compare[f"Hierarchical_{k}"].value_counts().sort_index()
    for cluster_id, cluster_size in hc_sizes.items():
        cluster_size_summary.append({
            "method": "Hierarchical",
            "k": k,
            "cluster": cluster_id,
            "size": cluster_size,
            "percent": round(cluster_size / len(rfm_compare) * 100, 2)
        })

cluster_size_df = pd.DataFrame(cluster_size_summary)

print("Cluster size comparison")
print(cluster_size_df.sort_values(["method", "k", "cluster"]))
## Compact RFM profile for each k =============================================================================================
def create_rfm_profile(data, cluster_col):
    profile = data.groupby(cluster_col).agg(
        Recency_Mean=("Recency", "mean"),
        Recency_Median=("Recency", "median"),
        Frequency_Mean=("Frequency", "mean"),
        Frequency_Median=("Frequency", "median"),
        Monetary_Mean=("Monetary", "mean"),
        Monetary_Median=("Monetary", "median"),
        Cluster_Size=("Customer ID", "count")
    ).reset_index()

    profile["Cluster_Pct"] = round(profile["Cluster_Size"] / len(data) * 100, 2)
    profile = profile.rename(columns={cluster_col: "Cluster"})
    return profile.round(2)

rfm_profiles = {}
for k in candidate_k:
    rfm_profiles[f"KMeans_{k}"] = create_rfm_profile(rfm_compare, f"KMeans_{k}")
    rfm_profiles[f"Hierarchical_{k}"] = create_rfm_profile(rfm_compare, f"Hierarchical_{k}")    
print("RFM Profiles for K-Means and Hierarchical Clustering")
for key, profile in rfm_profiles.items():
    print(f"\n=== {key} ===")
    print(profile)  
            
