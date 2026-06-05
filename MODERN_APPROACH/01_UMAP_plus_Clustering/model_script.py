"""
UMAP + Clustering Pipeline
Dataset: Digits subset (64 fitur pixel) → UMAP reduksi → K-Means / HDBSCAN
Menunjukkan kekuatan UMAP untuk high-dimensional data vs PCA
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
import warnings
warnings.filterwarnings('ignore')

try:
    import umap
    print("Menggunakan umap-learn")
except ImportError:
    print("UMAP tidak tersedia. Install: pip install umap-learn")
    import sys; sys.exit(1)

try:
    import hdbscan
    HDBSCAN = hdbscan.HDBSCAN
except ImportError:
    from sklearn.cluster import HDBSCAN

sns.set_theme(style='whitegrid')
np.random.seed(42)

# ============================================================
# STEP 1: LOAD DATA
# ============================================================

df = pd.read_csv('dataset/data.csv')
X_raw = df[[c for c in df.columns if c != 'label']].values
y_true = df['label'].values

print(f"Shape: {df.shape} — {X_raw.shape[1]} fitur pixel")
print(f"Label unik: {sorted(np.unique(y_true))}")
print(f"Distribusi digit: {dict(zip(*np.unique(y_true, return_counts=True)))}")

# ============================================================
# STEP 2: PREPROCESSING
# ============================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
print(f"\nSetelah scaling — mean: {X_scaled.mean():.4f}, std: {X_scaled.std():.4f}")

# ============================================================
# STEP 3: REDUKSI DIMENSI — PCA vs UMAP (PERBANDINGAN)
# ============================================================

# PCA 2D
pca_2d = PCA(n_components=2, random_state=42)
X_pca = pca_2d.fit_transform(X_scaled)

# UMAP 2D untuk visualisasi
umap_2d = umap.UMAP(
    n_components=2,    # untuk visualisasi
    n_neighbors=15,    # ⭐ TUNING: 5=lokal, 50=global
    min_dist=0.1,      # ⭐ TUNING: 0=compact, 0.5=spread
    metric='euclidean',
    random_state=42
)
X_umap_2d = umap_2d.fit_transform(X_scaled)

# UMAP N-dim untuk clustering (lebih banyak dim = lebih banyak info)
umap_nd = umap.UMAP(
    n_components=10,   # ⭐ TUNING: 5-20 untuk clustering (bukan visualisasi)
    n_neighbors=15,
    min_dist=0.0,      # ℹ️ INFO: 0.0 = cluster lebih padat, bagus untuk clustering
    metric='euclidean',
    random_state=42
)
X_umap_nd = umap_nd.fit_transform(X_scaled)

# ============================================================
# STEP 4: VISUALISASI PERBANDINGAN PCA vs UMAP
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
warna = plt.cm.tab10

for digit in sorted(np.unique(y_true)):
    mask = y_true == digit
    axes[0].scatter(X_pca[mask,0], X_pca[mask,1], c=[warna(digit/10)],
                   s=20, alpha=0.7, label=str(digit))
    axes[1].scatter(X_umap_2d[mask,0], X_umap_2d[mask,1], c=[warna(digit/10)],
                   s=20, alpha=0.7, label=str(digit))

axes[0].set_title(f'PCA 2D ({pca_2d.explained_variance_ratio_.sum()*100:.0f}% variance)\n'
                  f'Cluster sering overlap', fontweight='bold')
axes[1].set_title('UMAP 2D\nCluster terpisah jauh lebih baik!', fontweight='bold')

for ax in axes:
    ax.legend(title='Digit', bbox_to_anchor=(1,1), fontsize=8, ncol=2)

plt.suptitle('PCA vs UMAP: Pemisahan Cluster pada Data Digits (64D)', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('umap_vs_pca.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 5: CLUSTERING DI ATAS UMAP EMBEDDING
# ============================================================

# K-Means di atas UMAP 10D
k_opt = len(np.unique(y_true))  # 10 digit = 10 cluster

kmeans_umap = KMeans(n_clusters=k_opt, n_init=20, random_state=42)
labels_umap = kmeans_umap.fit_predict(X_umap_nd)

# Bandingkan: K-Means langsung di data asli
kmeans_raw = KMeans(n_clusters=k_opt, n_init=20, random_state=42)
labels_raw = kmeans_raw.fit_predict(X_scaled)

# Bandingkan: K-Means di PCA
X_pca_10 = PCA(n_components=10, random_state=42).fit_transform(X_scaled)
kmeans_pca = KMeans(n_clusters=k_opt, n_init=20, random_state=42)
labels_pca = kmeans_pca.fit_predict(X_pca_10)

print("=== PERBANDINGAN KUALITAS CLUSTERING ===")
print(f"\nK-Means di data asli (64D):")
print(f"  Silhouette: {silhouette_score(X_scaled, labels_raw):.4f}")
print(f"  ARI vs ground truth: {adjusted_rand_score(y_true, labels_raw):.4f}")

print(f"\nK-Means di PCA 10D:")
print(f"  Silhouette: {silhouette_score(X_pca_10, labels_pca):.4f}")
print(f"  ARI vs ground truth: {adjusted_rand_score(y_true, labels_pca):.4f}")

print(f"\nK-Means di UMAP 10D:")
print(f"  Silhouette: {silhouette_score(X_umap_nd, labels_umap):.4f}")
print(f"  ARI vs ground truth: {adjusted_rand_score(y_true, labels_umap):.4f}")

# ============================================================
# STEP 6: HDBSCAN DI ATAS UMAP 2D (pipeline terkuat)
# ============================================================

try:
    hdb = HDBSCAN(min_cluster_size=10, min_samples=3)
    labels_hdbscan = hdb.fit_predict(X_umap_2d)
    n_c = len(set(labels_hdbscan)) - (1 if -1 in labels_hdbscan else 0)
    n_n = (labels_hdbscan == -1).sum()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # K-Means di UMAP 2D
    labels_km_2d = KMeans(n_clusters=k_opt, n_init=10, random_state=42).fit_predict(X_umap_2d)
    sc1 = axes[0].scatter(X_umap_2d[:,0], X_umap_2d[:,1], c=labels_km_2d, cmap='tab10', s=20, alpha=0.7)
    axes[0].set_title(f'K-Means (k={k_opt}) di UMAP 2D\nSil={silhouette_score(X_umap_2d, labels_km_2d):.3f}')

    # HDBSCAN di UMAP 2D
    for lbl in sorted(set(labels_hdbscan)):
        mask = labels_hdbscan == lbl
        if lbl == -1:
            axes[1].scatter(X_umap_2d[mask,0], X_umap_2d[mask,1], c='red', marker='x', s=50, label='Noise')
        else:
            axes[1].scatter(X_umap_2d[mask,0], X_umap_2d[mask,1], c=[warna(lbl/max(1,n_c))],
                           s=20, alpha=0.7, label=f'C{lbl}')
    axes[1].set_title(f'UMAP+HDBSCAN (pipeline terkuat!)\n{n_c} cluster, {n_n} noise')
    axes[1].legend(fontsize=7, ncol=2)

    plt.tight_layout()
    plt.savefig('umap_clustering.png', dpi=100, bbox_inches='tight')
    plt.show()
except Exception as e:
    print(f"HDBSCAN error: {e}")

# ============================================================
# STEP 7: PENGARUH n_neighbors
# ============================================================

print("\n=== PENGARUH n_neighbors UMAP ===")
fig, axes = plt.subplots(1, 4, figsize=(20, 4))
for i, nn in enumerate([5, 15, 30, 50]):
    u = umap.UMAP(n_components=2, n_neighbors=nn, min_dist=0.1, random_state=42)
    X_temp = u.fit_transform(X_scaled)
    lbl_temp = KMeans(n_clusters=k_opt, n_init=5, random_state=42).fit_predict(X_temp)
    sil_temp = silhouette_score(X_temp, lbl_temp)
    axes[i].scatter(X_temp[:,0], X_temp[:,1], c=lbl_temp, cmap='tab10', s=10, alpha=0.6)
    axes[i].set_title(f'n_neighbors={nn}\nSil={sil_temp:.3f}')
    print(f"  n_neighbors={nn}: Silhouette={sil_temp:.4f}")

plt.tight_layout()
plt.savefig('umap_n_neighbors.png', dpi=100, bbox_inches='tight')
plt.show()
