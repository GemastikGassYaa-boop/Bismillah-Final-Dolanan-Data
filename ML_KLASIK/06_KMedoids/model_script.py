"""
K-Medoids Clustering — Robust terhadap Outlier
Dataset: Credit Card Customers dengan outlier (nasabah saldo sangat tinggi)
Menunjukkan perbedaan K-Means vs K-Medoids saat ada outlier
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import warnings
warnings.filterwarnings('ignore')

# K-Medoids: coba sklearn_extra, fallback ke implementasi manual
try:
    from sklearn_extra.cluster import KMedoids
    print("Menggunakan sklearn_extra.cluster.KMedoids")
except ImportError:
    # Fallback: implementasi K-Medoids sederhana
    print("sklearn_extra tidak tersedia, pakai implementasi fallback")
    class KMedoids:
        """Implementasi K-Medoids sederhana sebagai fallback."""
        def __init__(self, n_clusters=3, metric='euclidean', max_iter=100, random_state=42):
            self.n_clusters = n_clusters
            self.metric = metric
            self.max_iter = max_iter
            self.random_state = random_state
            self.cluster_centers_ = None
            self.medoid_indices_ = None
            self.labels_ = None

        def fit(self, X):
            rng = np.random.RandomState(self.random_state)
            n = len(X)

            # Hitung distance matrix
            from scipy.spatial.distance import cdist
            D = cdist(X, X, metric=self.metric)

            # Inisialisasi medoid secara acak
            medoid_idx = rng.choice(n, self.n_clusters, replace=False)

            for _ in range(self.max_iter):
                # Assign tiap titik ke medoid terdekat
                labels = D[:, medoid_idx].argmin(axis=1)

                # Update medoid: titik dengan total jarak terkecil ke anggota clusternya
                new_medoids = []
                for k in range(self.n_clusters):
                    cluster_pts = np.where(labels == k)[0]
                    if len(cluster_pts) == 0:
                        new_medoids.append(medoid_idx[k])
                        continue
                    # Hitung total jarak tiap titik di cluster ke semua titik lain di cluster
                    sub_D = D[np.ix_(cluster_pts, cluster_pts)]
                    new_med = cluster_pts[sub_D.sum(axis=1).argmin()]
                    new_medoids.append(new_med)

                new_medoids = np.array(new_medoids)
                if np.all(new_medoids == medoid_idx):
                    break
                medoid_idx = new_medoids

            self.medoid_indices_ = medoid_idx
            self.cluster_centers_ = X[medoid_idx]
            self.labels_ = D[:, medoid_idx].argmin(axis=1)
            return self

        def fit_predict(self, X):
            self.fit(X)
            return self.labels_

sns.set_theme(style='whitegrid')
np.random.seed(42)

# ============================================================
# STEP 1: LOAD DATA
# ============================================================

df = pd.read_csv('dataset/data.csv')
print(f"Shape: {df.shape}")
print(df.describe().round(2))
print(f"\nBaris dengan balance sangat tinggi (outlier):")
print(df[df['balance'] > 10000])

# ============================================================
# STEP 2: FEATURE ENGINEERING
# Rasio lebih informatif dari nilai absolut untuk credit card
# ============================================================

df['utilization']   = (df['balance'] / df['credit_limit']).clip(0, 2)   # % kartu terpakai
df['payment_ratio'] = (df['payments'] / (df['balance'] + 1)).clip(0, 5)  # proporsi bayar
df['cash_ratio']    = (df['cash_advance'] / (df['credit_limit'] + 1)).clip(0, 1)

# Log-transform fitur yang sangat right-skewed
for col in ['balance', 'purchases', 'payments', 'cash_advance']:
    df[f'{col}_log'] = np.log1p(df[col])

fitur_clustering = ['balance_log', 'purchases_log', 'utilization', 'payment_ratio',
                    'purchases_freq', 'cash_ratio']

print(f"\nFitur yang dipakai: {fitur_clustering}")

# ============================================================
# STEP 3: PREPROCESSING
# Scaling — K-Medoids lebih robust tapi tetap perlu scale
# ============================================================

scaler = StandardScaler()
X = scaler.fit_transform(df[fitur_clustering])

# ============================================================
# STEP 4: DEMONSTRASI PERBEDAAN K-MEANS vs K-MEDOIDS
# Fokus pada 2 fitur untuk visualisasi yang jelas
# ============================================================

# Pakai balance vs purchases untuk demo outlier
X_demo = scaler.fit_transform(df[['balance_log', 'purchases_log']])

# K-Means
km = KMeans(n_clusters=3, n_init=10, random_state=42)
labels_km = km.fit_predict(X_demo)

# K-Medoids
kmed_demo = KMedoids(n_clusters=3, random_state=42) if 'sklearn_extra' in str(type(KMedoids)) else KMedoids(n_clusters=3, random_state=42)
labels_kmed = kmed_demo.fit_predict(X_demo)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
warna = plt.cm.Set1(np.linspace(0, 0.8, 3))

for k in range(3):
    mask_km = labels_km == k
    axes[0].scatter(df.loc[mask_km,'balance_log'], df.loc[mask_km,'purchases_log'],
                   c=[warna[k]], s=40, alpha=0.7, label=f'Cluster {k}')

# Centroid K-Means (dalam satuan asli log)
cents = scaler.inverse_transform(km.cluster_centers_)
axes[0].scatter(cents[:,0], cents[:,1], c='black', marker='X', s=200, zorder=5, label='Centroid')
axes[0].set_title('K-Means\n(Centroid bisa tertarik ke outlier)', fontweight='bold')
axes[0].set_xlabel('balance_log'); axes[0].set_ylabel('purchases_log')
axes[0].legend(fontsize=8)

for k in range(3):
    mask_kmed = labels_kmed == k
    axes[1].scatter(df.loc[mask_kmed,'balance_log'], df.loc[mask_kmed,'purchases_log'],
                   c=[warna[k]], s=40, alpha=0.7, label=f'Cluster {k}')

# Medoid K-Medoids (titik data nyata)
medoid_rows = df.iloc[kmed_demo.medoid_indices_]
axes[1].scatter(medoid_rows['balance_log'], medoid_rows['purchases_log'],
               c='black', marker='X', s=200, zorder=5, label='Medoid (titik nyata!)')
axes[1].set_title('K-Medoids\n(Medoid = pelanggan nyata yang representatif)', fontweight='bold')
axes[1].set_xlabel('balance_log'); axes[1].set_ylabel('purchases_log')
axes[1].legend(fontsize=8)

plt.suptitle('K-Means vs K-Medoids — Pengaruh Outlier', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('kmedoids_vs_kmeans.png', dpi=100, bbox_inches='tight')
plt.show()

print("\n=== MEDOID (PELANGGAN REPRESENTATIF TIAP CLUSTER) ===")
print(medoid_rows[['balance', 'purchases', 'credit_limit', 'payments']].round(0))

# ============================================================
# STEP 5: TRAINING MODEL FINAL (semua fitur)
# ============================================================

model = KMedoids(
    n_clusters=4,             # ⭐ TUNING WAJIB: pakai Elbow/Silhouette
    metric='euclidean',       # ⭐ TUNING: bisa 'manhattan' untuk robustness lebih
    max_iter=100,             # ℹ️ INFO: batas iterasi PAM
    random_state=42           # ⚠️ PERHATIKAN: reproduksibilitas
)

labels_full = model.fit_predict(X)
df['cluster'] = labels_full

n_k = len(set(labels_full))
print(f"\n=== MODEL FINAL ({n_k} cluster) ===")
print(f"Distribusi: {df['cluster'].value_counts().sort_index().to_dict()}")

# ============================================================
# STEP 6: EVALUASI
# ============================================================

sil  = silhouette_score(X, labels_full)
dbi  = davies_bouldin_score(X, labels_full)
chi  = calinski_harabasz_score(X, labels_full)

print(f"\nSilhouette Score     : {sil:.4f}")
print(f"Davies-Bouldin Index : {dbi:.4f}")
print(f"Calinski-Harabasz    : {chi:.4f}")

# ============================================================
# STEP 7: PROFILING CLUSTER
# ============================================================

print(f"\n=== PROFIL CLUSTER (nilai asli) ===")
cols_profile = ['balance', 'purchases', 'credit_limit', 'payments', 'cash_advance']
print(df.groupby('cluster')[cols_profile].mean().round(0))

print(f"\n=== MEDOID (PELANGGAN PALING REPRESENTATIF) ===")
if hasattr(model, 'medoid_indices_'):
    for k, idx in enumerate(model.medoid_indices_):
        print(f"\nCluster {k} — Pelanggan ID index {idx}:")
        print(df.iloc[idx][cols_profile].to_dict())
