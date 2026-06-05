"""
HDBSCAN — Hierarchical Density-Based Clustering
Dataset: make_blobs + noise (cluster dengan density berbeda + noise acak)
Menunjukkan keunggulan HDBSCAN vs DBSCAN saat density tidak seragam
"""

# ============================================================
# STEP 1: IMPORT
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# HDBSCAN perlu di-install terpisah: pip install hdbscan
# Di sklearn >= 1.3 juga tersedia sebagai sklearn.cluster.HDBSCAN
try:
    import hdbscan  # library hdbscan yang lebih lengkap
    HDBSCAN = hdbscan.HDBSCAN
    print("Menggunakan library hdbscan")
except ImportError:
    from sklearn.cluster import HDBSCAN  # sklearn 1.3+
    print("Menggunakan sklearn.cluster.HDBSCAN")

import warnings
warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')
np.random.seed(42)

# ============================================================
# STEP 2: LOAD DATA
# Dataset: make_blobs dengan densitas berbeda + noise acak
# Ini skenario HDBSCAN sangat unggul dibanding DBSCAN
# ============================================================

df = pd.read_csv('dataset/data.csv')
X_raw = df[['x1', 'x2']].values

print(f"Shape: {df.shape}")
print(f"Distribusi label asli:\n{df['true_label'].value_counts().sort_index()}")
print(f"  -1 = noise yang sengaja ditambahkan")

# Visualisasi data asli
fig, ax = plt.subplots(figsize=(7, 6))
for lbl in sorted(df['true_label'].unique()):
    mask = df['true_label'] == lbl
    if lbl == -1:
        ax.scatter(df.loc[mask,'x1'], df.loc[mask,'x2'], c='red', marker='x', s=100, label='Noise (true)')
    else:
        ax.scatter(df.loc[mask,'x1'], df.loc[mask,'x2'], s=30, alpha=0.7, label=f'Cluster {lbl}')
ax.set_title('Data dengan Noise (Ground Truth)')
ax.legend()
plt.tight_layout()
plt.savefig('hdbscan_data.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 3: PREPROCESSING
# ============================================================

scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# ============================================================
# STEP 4: TRAINING HDBSCAN
# ============================================================

# Perbedaan utama dari DBSCAN:
# - Tidak perlu eps! HDBSCAN menentukan sendiri level densitas
# - min_cluster_size lebih intuitif: "cluster minimal berisi X titik"
# - min_samples: seberapa 'konservatif' definisi core point
#   (None = sama dengan min_cluster_size)

model = hdbscan.HDBSCAN(
    min_cluster_size=10,  # ⭐ TUNING WAJIB: ukuran minimum cluster
                          # 5-15 untuk data kecil, 50-100 untuk data besar
    min_samples=5,        # ⭐ TUNING: kecilkan untuk lebih permisif
                          # None = sama dengan min_cluster_size (default aman)
    metric='euclidean',   # ⚠️ PERHATIKAN: sama dengan DBSCAN
    cluster_selection_method='eom',  # ⭐ TUNING: 'eom' (excess of mass) = cluster stabil
                                      # 'leaf' = cluster di level paling bawah hierarki
    prediction_data=True  # ℹ️ INFO: set True jika ingin soft clustering setelahnya
)

labels = model.fit_predict(X)

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise    = (labels == -1).sum()

df['cluster'] = labels

print(f"\n=== HASIL HDBSCAN ===")
print(f"Cluster ditemukan : {n_clusters}")
print(f"Noise points      : {n_noise} ({n_noise/len(X)*100:.1f}%)")
print(f"Distribusi        : {dict(zip(*np.unique(labels, return_counts=True)))}")

# ============================================================
# STEP 5: SOFT CLUSTERING (opsional — butuh prediction_data=True)
# ============================================================

# soft_clusters[i] = probabilitas titik i untuk tiap cluster
# Mirip GMM tapi density-based
try:
    soft_labels, soft_proba = hdbscan.approximate_predict(model, X)
    df['soft_proba'] = soft_proba.max(axis=1) if soft_proba.ndim > 1 else soft_proba
    print(f"\nSoft clustering berhasil!")
    print(f"Rata-rata kepercayaan: {df['soft_proba'].mean():.3f}")
except Exception as e:
    print(f"\nSoft clustering tidak tersedia: {e}")

# ============================================================
# STEP 6: EVALUASI
# ============================================================

mask_ok = labels != -1
if n_clusters >= 2 and mask_ok.sum() > 10:
    sil  = silhouette_score(X[mask_ok], labels[mask_ok])
    dbi  = davies_bouldin_score(X[mask_ok], labels[mask_ok])
    chi  = calinski_harabasz_score(X[mask_ok], labels[mask_ok])
    print(f"\n=== EVALUASI (tanpa noise points) ===")
    print(f"Silhouette Score     : {sil:.4f}")
    print(f"Davies-Bouldin Index : {dbi:.4f}")
    print(f"Calinski-Harabasz    : {chi:.4f}")

# ============================================================
# STEP 7: VISUALISASI — Perbandingan dengan DBSCAN
# ============================================================

from sklearn.cluster import DBSCAN as skDBSCAN

# DBSCAN dengan parameter yang perlu di-tune manual
dbscan_model = skDBSCAN(eps=0.4, min_samples=5)
labels_db = dbscan_model.fit_predict(X)
n_c_db = len(set(labels_db)) - (1 if -1 in labels_db else 0)
n_n_db = (labels_db == -1).sum()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
cmap = plt.cm.tab10

# Ground Truth
for lbl in sorted(df['true_label'].unique()):
    mask = df['true_label'] == lbl
    if lbl == -1:
        axes[0].scatter(X_raw[mask,0], X_raw[mask,1], c='red', marker='x', s=80)
    else:
        axes[0].scatter(X_raw[mask,0], X_raw[mask,1], c=[cmap(lbl)], s=30, alpha=0.8)
axes[0].set_title('Ground Truth', fontweight='bold')

# DBSCAN
for lbl in sorted(set(labels_db)):
    mask = labels_db == lbl
    if lbl == -1:
        axes[1].scatter(X_raw[mask,0], X_raw[mask,1], c='red', marker='x', s=80, label='Noise')
    else:
        axes[1].scatter(X_raw[mask,0], X_raw[mask,1], c=[cmap(lbl % 10)], s=30, alpha=0.8, label=f'C{lbl}')
axes[1].set_title(f'DBSCAN\n{n_c_db} cluster, {n_n_db} noise ({n_n_db/len(X)*100:.0f}%)', fontweight='bold')
axes[1].legend(fontsize=8)

# HDBSCAN
for lbl in sorted(set(labels)):
    mask = labels == lbl
    if lbl == -1:
        axes[2].scatter(X_raw[mask,0], X_raw[mask,1], c='red', marker='x', s=80, label='Noise')
    else:
        axes[2].scatter(X_raw[mask,0], X_raw[mask,1], c=[cmap(lbl % 10)], s=30, alpha=0.8, label=f'C{lbl}')
axes[2].set_title(f'HDBSCAN\n{n_clusters} cluster, {n_noise} noise ({n_noise/len(X)*100:.0f}%)', fontweight='bold')
axes[2].legend(fontsize=8)

plt.suptitle('Perbandingan DBSCAN vs HDBSCAN', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('hdbscan_comparison.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 8: PENGARUH min_cluster_size
# ============================================================

print("\n=== PENGARUH min_cluster_size ===")
for mcs in [3, 10, 30, 60]:
    m = hdbscan.HDBSCAN(min_cluster_size=mcs)
    lbl = m.fit_predict(X)
    n_c = len(set(lbl)) - (1 if -1 in lbl else 0)
    n_n = (lbl == -1).sum()
    print(f"  min_cluster_size={mcs:3d}: {n_c} cluster, {n_n} noise ({n_n/len(X)*100:.0f}%)")

print("\nINSIGHT:")
print("  min_cluster_size kecil → lebih banyak cluster kecil + lebih banyak noise")
print("  min_cluster_size besar → cluster lebih besar dan robust")
print("  🔥 TRICK: mulai dari 2*sqrt(n) sebagai patokan awal")

# ============================================================
# STEP 9: CLUSTER PROFILING
# ============================================================

print(f"\n=== PROFIL CLUSTER (hanya non-noise) ===")
non_noise = df[df['cluster'] >= 0]
print(non_noise.groupby('cluster')[['x1','x2']].agg(['mean','std']).round(3))
