"""
Bisecting K-Means — Hierarchical Divisive Clustering
Dataset: Mall Customers (sama dengan K-Means untuk perbandingan langsung)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import BisectingKMeans, KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import warnings
warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')
np.random.seed(42)

# ============================================================
# STEP 1: LOAD DATA
# ============================================================

df = pd.read_csv('dataset/data.csv')
print(f"Shape: {df.shape}")
print(df.describe().round(2))

fitur = ['Annual_Income_k', 'Spending_Score']

# ============================================================
# STEP 2: PREPROCESSING
# ============================================================

scaler = StandardScaler()
X = scaler.fit_transform(df[fitur])

# ============================================================
# STEP 3: MENCARI k OPTIMAL
# ============================================================

k_range = range(2, 11)
sil_bisect, sil_kmeans = [], []

for k in k_range:
    bkm = BisectingKMeans(n_clusters=k, init='k-means++', n_init=3, random_state=42)
    lbl_b = bkm.fit_predict(X)
    sil_bisect.append(silhouette_score(X, lbl_b))

    km  = KMeans(n_clusters=k, n_init=10, random_state=42)
    lbl_k = km.fit_predict(X)
    sil_kmeans.append(silhouette_score(X, lbl_k))

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(list(k_range), sil_bisect, 'bo-', linewidth=2, label='Bisecting K-Means')
ax.plot(list(k_range), sil_kmeans, 'rs--', linewidth=2, alpha=0.7, label='K-Means biasa')
k_opt = list(k_range)[sil_bisect.index(max(sil_bisect))]
ax.axvline(x=k_opt, color='blue', linestyle=':', label=f'k={k_opt} (BKM optimal)')
ax.set_xlabel('k'); ax.set_ylabel('Silhouette Score')
ax.set_title('Bisecting K-Means vs K-Means: Silhouette per k')
ax.legend()
plt.tight_layout()
plt.savefig('bisecting_silhouette.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 4: TRAINING MODEL FINAL
# ============================================================

# bisecting_strategy: 'biggest_inertia' = bisect cluster dengan spread terbesar
#                     'largest_cluster' = bisect cluster dengan anggota terbanyak

model = BisectingKMeans(
    n_clusters=5,                         # ⭐ TUNING WAJIB: jumlah cluster
    init='k-means++',                     # inisialisasi tiap bisect
    n_init=3,                             # ⭐ TUNING: ulang tiap bisect N kali
    max_iter=300,                         # batas iterasi per bisect
    bisecting_strategy='biggest_inertia', # ⭐ TUNING: strategi memilih cluster yang di-bisect
    random_state=42                       # ⚠️ PERHATIKAN: reproduksibilitas
)

labels = model.fit_predict(X)
df['cluster'] = labels

print(f"\n=== HASIL BISECTING K-MEANS ===")
print(f"Inertia  : {model.inertia_:.2f}")
print(f"Distribusi: {df['cluster'].value_counts().sort_index().to_dict()}")

# ============================================================
# STEP 5: EVALUASI DAN PERBANDINGAN
# ============================================================

# Bandingkan dengan K-Means biasa (k sama)
labels_km = KMeans(n_clusters=5, n_init=20, random_state=42).fit_predict(X)

sil_b  = silhouette_score(X, labels)
dbi_b  = davies_bouldin_score(X, labels)
chi_b  = calinski_harabasz_score(X, labels)

sil_k  = silhouette_score(X, labels_km)
dbi_k  = davies_bouldin_score(X, labels_km)
chi_k  = calinski_harabasz_score(X, labels_km)

print(f"\n{'Metrik':<25} {'BisectingKMeans':>17} {'K-Means':>10}")
print("-" * 55)
print(f"{'Silhouette Score':<25} {sil_b:>17.4f} {sil_k:>10.4f}")
print(f"{'Davies-Bouldin':<25} {dbi_b:>17.4f} {dbi_k:>10.4f}")
print(f"{'Calinski-Harabasz':<25} {chi_b:>17.1f} {chi_k:>10.1f}")

# ============================================================
# STEP 6: VISUALISASI PERBANDINGAN
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
warna = plt.cm.Set1(np.linspace(0, 0.9, 5))

for k in range(5):
    mask_b = labels == k
    axes[0].scatter(df.loc[mask_b,'Annual_Income_k'], df.loc[mask_b,'Spending_Score'],
                   c=[warna[k]], s=50, alpha=0.8, label=f'C{k}')
cents_b = scaler.inverse_transform(model.cluster_centers_)
axes[0].scatter(cents_b[:,0], cents_b[:,1], c='black', marker='X', s=200, zorder=5)
axes[0].set_title(f'Bisecting K-Means\nSil={sil_b:.4f}', fontweight='bold')
axes[0].legend(fontsize=8)

for k in range(5):
    mask_k = labels_km == k
    axes[1].scatter(df.loc[mask_k,'Annual_Income_k'], df.loc[mask_k,'Spending_Score'],
                   c=[warna[k]], s=50, alpha=0.8, label=f'C{k}')
km_model = KMeans(n_clusters=5, n_init=20, random_state=42).fit(X)
cents_k = scaler.inverse_transform(km_model.cluster_centers_)
axes[1].scatter(cents_k[:,0], cents_k[:,1], c='black', marker='X', s=200, zorder=5)
axes[1].set_title(f'K-Means biasa\nSil={sil_k:.4f}', fontweight='bold')
axes[1].legend(fontsize=8)

plt.suptitle('Bisecting K-Means vs K-Means (k=5)', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('bisecting_vs_kmeans.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 7: PROFILING
# ============================================================

print(f"\n=== PROFIL CLUSTER ===")
print(df.groupby('cluster')[fitur+['Age']].mean().round(1))
