"""
Agglomerative Hierarchical Clustering
Dataset: Mall Customers (simulasi customer segmentation)
Keunikan: menghasilkan dendrogram — visualisasi hierarki cluster
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import squareform
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid')
np.random.seed(42)

# ============================================================
# STEP 1: LOAD DATA
# ============================================================

n = 200
dfs = []
segmen = {
    'hemat': {'income': (20,45), 'spending': (10,35), 'n': 50},
    'standar': {'income': (45,80), 'spending': (35,65), 'n': 60},
    'premium': {'income': (75,130), 'spending': (60,95), 'n': 50},
    'konsumtif': {'income': (20,45), 'spending': (65,95), 'n': 40},
}
for nama, p in segmen.items():
    dfs.append(pd.DataFrame({
        'Annual_Income_k': np.random.uniform(*p['income'], p['n']).round(0).astype(int),
        'Spending_Score' : np.random.uniform(*p['spending'], p['n']).round(0).astype(int),
        'Age'            : np.random.normal(38, 12, p['n']).clip(18, 70).round(0).astype(int)
    }))
df = pd.concat(dfs, ignore_index=True)

print(f"Shape: {df.shape}")
print(df.describe().round(2))

# ============================================================
# STEP 2: PREPROCESSING
# ============================================================

fitur   = ['Annual_Income_k', 'Spending_Score']
scaler  = StandardScaler()
X       = scaler.fit_transform(df[fitur])

# ============================================================
# STEP 3: DENDROGRAM — Kekuatan Utama Agglomerative
# Dendrogram menunjukkan HIERARKI penggabungan cluster
# Tinggi garis horizontal = jarak saat dua cluster digabung
# "Potong" dendrogram di ketinggian tertentu = pilih k
# ============================================================

# Hitung linkage matrix menggunakan scipy (untuk dendrogram)
# method='ward' meminimalkan total within-cluster variance (paling populer)
linkage_matrix = linkage(X, method='ward')

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# Dendrogram lengkap
ax1 = axes[0]
dendrogram(
    linkage_matrix,
    ax=ax1,
    truncate_mode='level',  # 'level' = tampilkan hanya n level dari bawah
    p=5,                    # tampilkan 5 level saja (dataset kecil: bisa tampilkan semua)
    leaf_rotation=90,
    leaf_font_size=8,
    color_threshold=2.5     # garis merah horizontal = threshold pemotongan
)
ax1.axhline(y=2.5, color='red', linestyle='--', linewidth=2, label='threshold k=4')
ax1.set_title('Dendrogram — Hierarki Cluster\n(potong garis merah = pilih k)', fontweight='bold')
ax1.set_xlabel('Indeks Sampel')
ax1.set_ylabel('Jarak (Ward)')
ax1.legend()

# Plot silhouette untuk pilih k
k_range = range(2, 9)
sil_scores = []
for k in k_range:
    agg = AgglomerativeClustering(n_clusters=k, linkage='ward')
    lbl = agg.fit_predict(X)
    sil_scores.append(silhouette_score(X, lbl))

axes[1].plot(list(k_range), sil_scores, 'go-', linewidth=2, markersize=8)
axes[1].set_title('Silhouette Score vs k', fontweight='bold')
axes[1].set_xlabel('k'); axes[1].set_ylabel('Silhouette Score')
k_opt = list(k_range)[sil_scores.index(max(sil_scores))]
axes[1].axvline(x=k_opt, color='red', linestyle='--', label=f'k={k_opt} (terbaik)')
axes[1].legend()

plt.tight_layout()
plt.savefig('agglomerative_dendrogram.png', dpi=100, bbox_inches='tight')
plt.show()

print(f"k optimal dari Silhouette: {k_opt}")

# ============================================================
# STEP 4: TRAINING MODEL FINAL
# ============================================================

# linkage mengontrol bagaimana jarak antar cluster dihitung:
# 'ward'     : ⭐ REKOMENDASI — minimasi variance, cluster seimbang
# 'complete' : jarak = antara 2 titik terjauh antar cluster (compact)
# 'average'  : jarak = rata-rata semua pasangan titik (balance)
# 'single'   : jarak = antara 2 titik terdekat antar cluster (bisa chain effect!)

model = AgglomerativeClustering(
    n_clusters=4,       # ⭐ TUNING WAJIB: pilih dari dendrogram / silhouette
    linkage='ward',     # ⭐ TUNING: 'ward' paling robust untuk data cluster seimbang
    metric='euclidean'  # ⚠️ PERHATIKAN: 'euclidean' hanya valid untuk linkage='ward'
)

labels = model.fit_predict(X)
df['cluster'] = labels

print(f"\n=== HASIL AGGLOMERATIVE ===")
print(f"Distribusi cluster: {df['cluster'].value_counts().sort_index().to_dict()}")

# ============================================================
# STEP 5: EVALUASI
# ============================================================

sil  = silhouette_score(X, labels)
dbi  = davies_bouldin_score(X, labels)
chi  = calinski_harabasz_score(X, labels)

print(f"\nSilhouette Score     : {sil:.4f}")
print(f"Davies-Bouldin Index : {dbi:.4f}")
print(f"Calinski-Harabasz    : {chi:.4f}")

# ============================================================
# STEP 6: VISUALISASI
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

warna = plt.cm.Set1(np.linspace(0, 0.9, 4))
for k_idx in range(4):
    mask = df['cluster'] == k_idx
    axes[0].scatter(df.loc[mask, 'Annual_Income_k'], df.loc[mask, 'Spending_Score'],
                   c=[warna[k_idx]], label=f'Cluster {k_idx}', s=50, alpha=0.8)
axes[0].set_xlabel('Annual Income (k$)'); axes[0].set_ylabel('Spending Score')
axes[0].set_title('Agglomerative Clustering (k=4)', fontweight='bold')
axes[0].legend()

# Perbandingan linkage methods
linkage_methods = ['ward', 'complete', 'average', 'single']
for i, method in enumerate(linkage_methods):
    try:
        agg_temp = AgglomerativeClustering(
            n_clusters=4,
            linkage=method,
            metric='euclidean'
        )
        lbl_temp = agg_temp.fit_predict(X)
        sil_temp = silhouette_score(X, lbl_temp)
        print(f"  linkage='{method}': Silhouette={sil_temp:.4f}")
    except Exception:
        print(f"  linkage='{method}': tidak kompatibel dengan metric ini")

# ============================================================
# STEP 7: PROFILING
# ============================================================

print(f"\n=== PROFIL CLUSTER ===")
print(df.groupby('cluster')[fitur + ['Age']].mean().round(1))
