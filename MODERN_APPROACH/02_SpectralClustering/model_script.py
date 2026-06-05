"""
Spectral Clustering — Graph-Based Non-Convex Clustering
Dataset: make_circles (cincin dalam cincin) — K-Means gagal total di sini
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import SpectralClustering, KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')
np.random.seed(42)

# ============================================================
# STEP 1: LOAD DATA
# ============================================================

df = pd.read_csv('dataset/data.csv')
X_raw = df[['x1', 'x2']].values
y_true = df['true_label'].values

print(f"Shape: {df.shape}")
print(f"Distribusi label: {dict(zip(*np.unique(y_true, return_counts=True)))}")

# ============================================================
# STEP 2: PREPROCESSING
# ============================================================

scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# ============================================================
# STEP 3: DEMO KEGAGALAN K-MEANS
# ============================================================

labels_km = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X)

fig, axes = plt.subplots(1, 4, figsize=(20, 4))

axes[0].scatter(X_raw[:,0], X_raw[:,1], c=y_true, cmap='Set1', s=20)
axes[0].set_title('Ground Truth\n(Cincin dalam cincin)')

axes[1].scatter(X_raw[:,0], X_raw[:,1], c=labels_km, cmap='Set1', s=20)
axes[1].set_title('K-Means (k=2)\n❌ Gagal total!')

# DBSCAN
labels_db = DBSCAN(eps=0.15, min_samples=5).fit_predict(X)
n_c_db = len(set(labels_db)) - (1 if -1 in labels_db else 0)
axes[2].scatter(X_raw[:,0], X_raw[:,1], c=labels_db, cmap='Set1', s=20)
axes[2].set_title(f'DBSCAN\n✅ OK ({n_c_db} cluster)')

# ============================================================
# STEP 4: TRAINING SPECTRAL CLUSTERING
# ============================================================

model = SpectralClustering(
    n_clusters=2,               # ⭐ TUNING WAJIB: jumlah cluster
    affinity='rbf',             # ⭐ TUNING: 'rbf' atau 'nearest_neighbors'
    gamma=1.0,                  # ⭐ TUNING: lebar kernel RBF (untuk affinity='rbf')
    assign_labels='kmeans',     # ℹ️ INFO: cara assign label setelah spektral embedding
    random_state=42,            # ⚠️ PERHATIKAN: reproduksibilitas
    n_init=10                   # ⭐ TUNING: stabilisasi K-Means di dalam
)

labels_sc = model.fit_predict(X)

axes[3].scatter(X_raw[:,0], X_raw[:,1], c=labels_sc, cmap='Set1', s=20)
sil_sc = silhouette_score(X, labels_sc)
axes[3].set_title(f'Spectral Clustering\n✅ Berhasil! Sil={sil_sc:.3f}')

plt.suptitle('Perbandingan Algoritma pada Data Cincin (make_circles)', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('spectral_comparison.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 5: EVALUASI
# ============================================================

print(f"\n=== EVALUASI ===")
for name, lbl in [('K-Means', labels_km), ('DBSCAN', labels_db), ('Spectral', labels_sc)]:
    try:
        mask = lbl != -1
        if len(set(lbl[mask])) >= 2:
            sil = silhouette_score(X[mask], lbl[mask])
            dbi = davies_bouldin_score(X[mask], lbl[mask])
            print(f"{name:<15}: Sil={sil:.4f}, DBI={dbi:.4f}")
        else:
            print(f"{name:<15}: Kurang dari 2 cluster")
    except Exception as e:
        print(f"{name}: {e}")

# ============================================================
# STEP 6: PENGARUH GAMMA
# ============================================================

print("\n=== PENGARUH GAMMA (affinity=rbf) ===")
fig, axes = plt.subplots(1, 5, figsize=(22, 3))

for i, gamma_val in enumerate([0.1, 0.5, 1.0, 2.0, 5.0]):
    sc_temp = SpectralClustering(n_clusters=2, affinity='rbf', gamma=gamma_val, random_state=42)
    lbl_temp = sc_temp.fit_predict(X)
    sil_temp = silhouette_score(X, lbl_temp)
    axes[i].scatter(X_raw[:,0], X_raw[:,1], c=lbl_temp, cmap='Set1', s=15)
    axes[i].set_title(f'gamma={gamma_val}\nSil={sil_temp:.3f}')
    print(f"  gamma={gamma_val}: Silhouette={sil_temp:.4f}")

plt.tight_layout()
plt.savefig('spectral_gamma.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 7: PROFILING CLUSTER
# ============================================================

df['cluster'] = labels_sc
print(f"\n=== PROFIL CLUSTER ===")
print(df.groupby('cluster')[['x1','x2']].agg(['mean','std']).round(3))
