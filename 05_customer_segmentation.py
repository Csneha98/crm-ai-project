"""
=============================================================================
Phase 6: Customer Segmentation (Clustering)
Enterprise AI-Powered Customer Analytics - Salesforce/Zoho CRM
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json, joblib, warnings

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.cluster.hierarchy import dendrogram, linkage

warnings.filterwarnings("ignore")
np.random.seed(42)

print("=" * 70)
print("  Phase 6: Customer Segmentation (Clustering)")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Loading clustering data...")

X_clus = np.load("data/processed/X_clustering.npy")
df_master = pd.read_csv("data/processed/master_customer_dataset.csv")

with open("data/processed/feature_config.json") as f:
    features = json.load(f)
clus_features = features["clus_features"]

print(f"  ✓ Clustering data shape: {X_clus.shape}")
print(f"  ✓ Features: {clus_features}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Determine Optimal K (Elbow + Silhouette)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Finding optimal number of clusters...")

k_range = range(2, 11)
inertias, silhouettes, db_scores, ch_scores = [], [], [], []

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_clus)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_clus, labels))
    db_scores.append(davies_bouldin_score(X_clus, labels))
    ch_scores.append(calinski_harabasz_score(X_clus, labels))
    print(f"  K={k:2d} | Inertia={km.inertia_:10.0f} | "
          f"Silhouette={silhouettes[-1]:.4f} | DB={db_scores[-1]:.4f}")

# Plot Elbow + Silhouette
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Optimal Cluster Selection", fontsize=14, fontweight="bold")

axes[0].plot(list(k_range), inertias, "bo-", lw=2, markersize=8)
axes[0].axvline(x=4, color="red", linestyle="--", label="Optimal K=4")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("Inertia")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(list(k_range), silhouettes, "rs-", lw=2, markersize=8)
axes[1].axvline(x=4, color="blue", linestyle="--", label="Optimal K=4")
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/plots/08_optimal_clusters.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  ✓ Optimal cluster selection plot saved")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: KMeans with K=4 (Best)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Fitting KMeans (K=4)...")

OPTIMAL_K = 4
kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=20, max_iter=500)
cluster_labels = kmeans.fit_predict(X_clus)

sil  = silhouette_score(X_clus, cluster_labels)
db   = davies_bouldin_score(X_clus, cluster_labels)
ch   = calinski_harabasz_score(X_clus, cluster_labels)

print(f"  ✓ Silhouette Score    : {sil:.4f}")
print(f"  ✓ Davies-Bouldin Index: {db:.4f}")
print(f"  ✓ Calinski-Harabasz   : {ch:.4f}")

df_master["Cluster_ID"] = cluster_labels

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Cluster Profiling & Labeling
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] Profiling clusters...")

profile_cols = clus_features + ["Churn_Probability", "Predicted_Next_Quarter_Revenue", "Churn"]
cluster_profile = df_master.groupby("Cluster_ID")[profile_cols].mean().round(3)

print("\n  Cluster Profile (Mean Values):")
print(cluster_profile.to_string())

# Assign business labels based on profile
# High Rev + High Engagement = Champions
# High Rev + Low Engagement  = At Risk
# Low Rev  + High Engagement = Growth Potential
# Low Rev  + Low Engagement  = Dormant

def assign_label(row):
    rev = row["Total_Revenue"] if "Total_Revenue" in row else row.get("Predicted_Next_Quarter_Revenue", 0)
    eng = row["Engagement_Score"]
    churn_prob = row["Churn_Probability"]

    if eng > cluster_profile["Engagement_Score"].median() and churn_prob < 0.3:
        return "Champions"
    elif churn_prob > 0.5:
        return "High Risk"
    elif rev > cluster_profile["Predicted_Next_Quarter_Revenue"].median():
        return "Growth Potential"
    else:
        return "Dormant"

cluster_label_map = {}
for cid in range(OPTIMAL_K):
    row = df_master[df_master["Cluster_ID"] == cid][
        ["Engagement_Score", "Churn_Probability", "Predicted_Next_Quarter_Revenue"]
    ].mean()
    eng_med = df_master["Engagement_Score"].median()
    rev_med = df_master["Predicted_Next_Quarter_Revenue"].median()
    churn_med = df_master["Churn_Probability"].median()

    if row["Engagement_Score"] > eng_med and row["Churn_Probability"] < churn_med:
        label = "Champions"
    elif row["Churn_Probability"] > 0.5:
        label = "High Risk"
    elif row["Predicted_Next_Quarter_Revenue"] > rev_med:
        label = "Growth Potential"
    else:
        label = "Dormant"
    cluster_label_map[cid] = label

print(f"\n  Cluster Labels: {cluster_label_map}")
df_master["Segment_Label"] = df_master["Cluster_ID"].map(cluster_label_map)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: PCA Visualization
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5] PCA-based cluster visualization...")

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_clus)

colors = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12"]
labels = [cluster_label_map[i] for i in range(OPTIMAL_K)]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Customer Segmentation — KMeans Clustering", fontsize=14, fontweight="bold")

# PCA Scatter
for cid in range(OPTIMAL_K):
    mask = cluster_labels == cid
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=colors[cid], label=labels[cid], alpha=0.5, s=20)
axes[0].set_title("PCA 2D Cluster Visualization")
axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
axes[0].legend(title="Segment")
axes[0].grid(alpha=0.3)

# Cluster size distribution
seg_counts = df_master["Segment_Label"].value_counts()
axes[1].bar(seg_counts.index, seg_counts.values,
            color=["#2ecc71", "#e74c3c", "#3498db", "#f39c12"][:len(seg_counts)],
            edgecolor="black")
axes[1].set_title("Customer Count by Segment")
axes[1].set_ylabel("Number of Customers")
for bar, val in zip(axes[1].patches, seg_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                 f"{val:,}", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("outputs/plots/09_cluster_visualization.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Cluster visualization saved")

# Cluster Radar Chart
fig, axes = plt.subplots(1, OPTIMAL_K, figsize=(20, 6),
                          subplot_kw=dict(polar=True))
radar_features = ["Avg_Usage_Intensity", "Engagement_Score", "Renewal_Rate",
                   "Payment_Reliability", "Customer_Value_Score"]
display_labels = ["Usage", "Engagement", "Renewal", "Payment", "Value"]

for cid, ax in enumerate(axes):
    values = df_master[df_master["Cluster_ID"] == cid][radar_features].mean().values
    values = (values - values.min()) / (values.max() - values.min() + 1e-9)
    values = np.append(values, values[0])
    angles = np.linspace(0, 2 * np.pi, len(radar_features), endpoint=False).tolist()
    angles += angles[:1]

    ax.plot(angles, values, "o-", color=colors[cid], linewidth=2)
    ax.fill(angles, values, color=colors[cid], alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(display_labels, size=9)
    ax.set_title(f"Cluster {cid}\n{cluster_label_map[cid]}", fontweight="bold", pad=15)
    ax.set_ylim(0, 1)

fig.suptitle("Segment Behavioral Radar Chart", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/plots/10_cluster_radar.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Radar chart saved")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Save Model + Data
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Saving clustering model and results...")

joblib.dump(kmeans, "models/kmeans_clustering.pkl")
joblib.dump(pca,    "models/pca_visualizer.pkl")
joblib.dump(cluster_label_map, "models/cluster_label_map.pkl")

df_master.to_csv("data/processed/master_customer_dataset.csv", index=False)
cluster_profile.to_csv("outputs/reports/cluster_profiles.csv")

print(f"  ✓ KMeans model saved:     models/kmeans_clustering.pkl")
print(f"  ✓ Cluster labels added to master dataset")
print(f"  ✓ Cluster profiles saved: outputs/reports/cluster_profiles.csv")

print("\n[PHASE 6 COMPLETE] Customer Segmentation done.")
print(f"\n  Segment Distribution:")
for seg, count in df_master["Segment_Label"].value_counts().items():
    pct = count / len(df_master) * 100
    print(f"  {seg:<20}: {count:,} ({pct:.1f}%)")
