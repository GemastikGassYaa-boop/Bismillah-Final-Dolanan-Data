"""
Gaussian Mixture Model (GMM) — Soft Probabilistic Clustering
Dataset: Iris (sklearn) — distribusi fitur mendekati Gaussian
GMM memodelkan data sebagai campuran beberapa distribusi Gaussian
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid')
np.random.seed(42)

# ============================================================
# STEP 1: LOAD DATA — Iris Dataset
# ============================================================

iris = load_iris()
df   = pd.DataFrame(iris.data, columns=iris.feature_names)
df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

print(f"Shape: {df.shape}")
print(df.describe().round(2))
print(f"\nSkewness: {df.skew().round(3).to_dict()}")

# ============================================================
# STEP 2: PREPROCESSING
# ============================================================

scaler  = StandardScaler()
X       = scaler.fit_transform(df)

print(f"\nSetelah scaling — mean: {X.mean(axis=0).round(4)}, std: {X.std(axis=0).round(4)}")

# ============================================================
# STEP 3: MENCARI n_components OPTIMAL via BIC/AIC
# BIC dan AIC adalah kriteria pemilihan model berbasis likelihood
# BIC = -2 * log-likelihood + k * log(n)
# AIC = -2 * log-likelihood + 2 * k
# Keduanya: MAKIN KECIL MAKIN BAIK
# ============================================================

print("\n=== MENCARI N_COMPONENTS OPTIMAL (BIC & AIC) ===")

n_range = range(1, 10)
bic_list = []
aic_list = []

for n in n_range:
    gmm_temp = GaussianMixture(
        n_components=n,
        covariance_type='full',  # tipe kovarians: 'full' paling fleksibel
        n_init=3,
        random_state=42
    )
    gmm_temp.fit(X)
    bic_list.append(gmm_temp.bic(X))   # BIC: penalti lebih besar untuk model kompleks
    aic_list.append(gmm_temp.aic(X))   # AIC: penalti lebih kecil
    print(f"  n={n}: BIC={bic_list[-1]:.2f}, AIC={aic_list[-1]:.2f}")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(list(n_range), bic_list, 'bo-', linewidth=2, label='BIC')
ax.plot(list(n_range), aic_list, 'rs-', linewidth=2, label='AIC')
ax.axvline(x=list(n_range)[bic_list.index(min(bic_list))],
           color='blue', linestyle='--', alpha=0.5, label=f'BIC min (n={list(n_range)[bic_list.index(min(bic_list))]})')
ax.set_xlabel('n_components'); ax.set_ylabel('Score (lebih kecil = lebih baik)')
ax.set_title('BIC & AIC untuk Pemilihan n_components GMM', fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('gmm_bic_aic.png', dpi=100, bbox_inches='tight')
plt.show()

n_opt = list(n_range)[bic_list.index(min(bic_list))]
print(f"\nBIC optimal: n_components = {n_opt}")

# ============================================================
# STEP 4: TRAINING MODEL FINAL
# ============================================================

# GMM membuat probabilistik — tiap titik dapat probabilitas untuk tiap komponen
# covariance_type mengontrol bentuk cluster:
#   'full'      : tiap cluster punya covarians sendiri (paling fleksibel)
#   'tied'      : semua cluster berbagi covarians yang sama
#   'diag'      : hanya diagonal covarians (sumbu-axis aligned)
#   'spherical' : tiap cluster bundar tapi ukuran bisa beda (mirip K-Means)

model = GaussianMixture(
    n_components=3,         # ⭐ TUNING WAJIB: jumlah komponen Gaussian
    covariance_type='full', # ⭐ TUNING: 'full' fleksibel tapi butuh data lebih banyak
    n_init=10,              # ⭐ TUNING: restart untuk hindari local minimum
    max_iter=200,           # ℹ️ INFO: batas iterasi EM algorithm
    random_state=42,        # ⚠️ PERHATIKAN: set untuk reproduksibilitas
    tol=1e-3                # ℹ️ INFO: kriteria konvergensi (perbedaan log-likelihood)
)

model.fit(X)

# predict: label cluster (argmax probabilitas)
# predict_proba: probabilitas tiap titik untuk tiap komponen (soft assignment!)
labels          = model.predict(X)
proba           = model.predict_proba(X)   # shape: (n_samples, n_components)

df['cluster']   = labels
df['max_proba'] = proba.max(axis=1)       # kepercayaan tertinggi tiap titik

print(f"\n=== HASIL GMM ===")
print(f"Log-likelihood: {model.score(X) * len(X):.2f}")
print(f"Konvergen: {model.converged_}")
print(f"Iterasi  : {model.n_iter_}")
print(f"\nDistribusi cluster: {df['cluster'].value_counts().sort_index().to_dict()}")
print(f"\nKepercayaan assignment (max_proba):")
print(df.groupby('cluster')['max_proba'].describe().round(3))

# ============================================================
# STEP 5: EVALUASI
# ============================================================

sil  = silhouette_score(X, labels)
dbi  = davies_bouldin_score(X, labels)
chi  = calinski_harabasz_score(X, labels)
bic_final = model.bic(X)
aic_final = model.aic(X)

print(f"\n=== EVALUASI METRIK ===")
print(f"Silhouette Score     : {sil:.4f}")
print(f"Davies-Bouldin Index : {dbi:.4f}")
print(f"Calinski-Harabasz    : {chi:.4f}")
print(f"BIC (lebih kecil=baik): {bic_final:.2f}")
print(f"AIC (lebih kecil=baik): {aic_final:.2f}")

# ============================================================
# STEP 6: VISUALISASI
# ============================================================

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Label cluster (hard assignment)
warna = plt.cm.Set1(np.linspace(0, 0.9, model.n_components))
for k_idx in range(model.n_components):
    mask = labels == k_idx
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=[warna[k_idx]], label=f'Cluster {k_idx}', s=50, alpha=0.8)
axes[0].set_title('GMM — Hard Cluster Assignment', fontweight='bold')
axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
axes[0].legend()

# Plot 2: Probabilitas kepercayaan (soft assignment)
scatter = axes[1].scatter(X_pca[:, 0], X_pca[:, 1],
                          c=df['max_proba'], cmap='RdYlGn',
                          s=50, alpha=0.8, vmin=0.5, vmax=1.0)
plt.colorbar(scatter, ax=axes[1], label='Kepercayaan Assignment (max prob)')
axes[1].set_title('GMM — Kepercayaan Assignment\n(Hijau=yakin, Merah=ragu-ragu)', fontweight='bold')

plt.suptitle('Gaussian Mixture Model — Hasil Clustering', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('gmm_clusters.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 7: KEUNIKAN GMM — SOFT ASSIGNMENT
# Titik dengan probabilitas rendah = ambigu, bisa dianalisis lebih lanjut
# ============================================================

ambig_threshold = 0.7  # titik dengan max_proba < threshold = ambigu
n_ambig = (df['max_proba'] < ambig_threshold).sum()

print(f"\n=== SOFT ASSIGNMENT — KEUNIKAN GMM ===")
print(f"Titik ambigu (max_proba < {ambig_threshold}): {n_ambig}")
print(f"Contoh 5 titik paling ambigu:")
print(df.nsmallest(5, 'max_proba')[['sepal_length', 'petal_length', 'cluster', 'max_proba']].round(3))

print(f"\nINSIGHT: Titik ambigu bisa berarti:")
print(f"  1. Titik yang berada di batas antar cluster")
print(f"  2. Data dengan karakteristik campuran (tidak jelas masuk segmen mana)")
print(f"  3. Dalam konteks bisnis: pelanggan yang 'transisi' antar segmen")

# ============================================================
# STEP 8: PROFILING CLUSTER
# ============================================================

print("\n=== PROFIL CLUSTER ===")
print(df.groupby('cluster')[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']].mean().round(3))
