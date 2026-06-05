"""
DBSCAN Clustering — Deteksi Cluster Non-Konveks dan Outlier
Dataset: Make_moons (sklearn synthetic) — sengaja menunjukkan keunggulan DBSCAN
vs K-Means pada data non-konveks
"""

# ============================================================
# STEP 1: IMPORT
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_moons, make_blobs
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid')
np.random.seed(42)

# ============================================================
# STEP 2: LOAD DATA
# make_moons = dataset berbentuk 2 bulan sabit yang saling memeluk
# Ini adalah contoh KLASIK kasus DBSCAN menang vs K-Means
# ============================================================

# make_moons: buat data berbentuk bulan sabit (non-konveks)
# n_samples: jumlah titik data total
# noise    : tingkat noise/gangguan (0=sempurna, makin besar makin banyak noise)
X, y_true = make_moons(
    n_samples=300,  # total 300 titik
    noise=0.05,     # sedikit noise agar realistis
    random_state=42
)

df = pd.DataFrame(X, columns=['x1', 'x2'])
df['true_label'] = y_true  # simpan label asli hanya untuk referensi

print(f"Shape: {df.shape}")
print(f"Distribusi kelas asli: {df['true_label'].value_counts().to_dict()}")

# ============================================================
# STEP 3: TUNJUKKAN KELEMAHAN K-MEANS PADA DATA NON-KONVEKS
# Tujuan: memahami MENGAPA kita butuh DBSCAN
# ============================================================

# Scaling dulu
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[['x1', 'x2']])

# K-Means dengan k=2 (sesuai jumlah kelas asli)
kmeans = KMeans(n_clusters=2, init='k-means++', n_init=10, random_state=42)
labels_kmeans = kmeans.fit_predict(X_scaled)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Ground truth
axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap='Set1', s=40, alpha=0.8)
axes[0].set_title('Ground Truth\n(2 kelas bulan sabit)', fontweight='bold')

# K-Means
axes[1].scatter(X[:, 0], X[:, 1], c=labels_kmeans, cmap='Set1', s=40, alpha=0.8)
axes[1].set_title('K-Means (k=2)\n❌ GAGAL — memotong secara vertikal', fontweight='bold')

print("=== PERBANDINGAN K-MEANS VS DBSCAN ===")
print("K-Means gagal karena:   ")
print("  - Mengasumsikan cluster berbentuk bola (Voronoi boundary)")
print("  - Membagi berdasarkan jarak ke centroid")
print("  - Tidak bisa mengikuti bentuk melengkung")

# ============================================================
# STEP 4: MENCARI eps OPTIMAL — K-DISTANCE GRAPH
# Tujuan: eps adalah parameter terpenting DBSCAN
# ============================================================

MIN_SAMPLES = 5  # ⭐ TUNING: aturan praktis = 2 * n_features (tapi min 5)

# Hitung jarak ke tetangga ke-MIN_SAMPLES terdekat
nbrs = NearestNeighbors(n_neighbors=MIN_SAMPLES)
nbrs.fit(X_scaled)

# distances: jarak ke setiap tetangga (n_samples x n_neighbors)
distances, _ = nbrs.kneighbors(X_scaled)

# Ambil kolom terakhir (jarak ke tetangga paling jauh = tetangga ke-MIN_SAMPLES)
dist_sorted = np.sort(distances[:, -1])  # sort ascending untuk plot

axes[2].plot(dist_sorted, linewidth=2, color='steelblue')
axes[2].set_xlabel('Titik Data (diurutkan)')
axes[2].set_ylabel(f'Jarak ke tetangga ke-{MIN_SAMPLES}')
axes[2].set_title(f'K-Distance Graph\n(cari "elbow" = nilai eps optimal)', fontweight='bold')

# Tandai area elbow (sekitar 0.1-0.3 untuk data ini)
axes[2].axhline(y=0.15, color='red', linestyle='--', alpha=0.7, label='eps kandidat = 0.15')
axes[2].legend()

plt.tight_layout()
plt.savefig('dbscan_analysis.png', dpi=100, bbox_inches='tight')
plt.show()

print(f"\nDari K-Distance Graph:")
print(f"  Elbow terlihat sekitar eps = 0.15-0.2")
print(f"  Ini yang akan kita pakai!")

# ============================================================
# STEP 5: TRAINING DBSCAN
# ============================================================

# --- Inisialisasi Model ---
# eps        : ⭐ TUNING WAJIB | radius neighborhood (lihat k-distance graph!)
#              Terlalu kecil = semua jadi noise; terlalu besar = semua satu cluster
# min_samples: ⭐ TUNING | minimum anggota untuk jadi core point
#              Aturan praktis: 2 × n_features, atau min 5
# metric     : ⚠️ PERHATIKAN | 'euclidean' default, 'manhattan' untuk high-dim
# algorithm  : ℹ️ INFO | 'auto' pilih yang paling efisien
model = DBSCAN(
    eps=0.15,           # ⭐ TUNING: radius neighborhood — nilai dari k-distance graph
    min_samples=5,      # ⭐ TUNING: min anggota untuk jadi core point
    metric='euclidean', # ⚠️ PERHATIKAN: pakai 'euclidean' untuk data sudah di-scale
    algorithm='auto'    # ℹ️ INFO: 'auto' pilih kd_tree/ball_tree otomatis
)

labels_dbscan = model.fit_predict(X_scaled)  # -1 = noise, >= 0 = cluster

# Hitung statistik hasil
n_clusters    = len(set(labels_dbscan)) - (1 if -1 in labels_dbscan else 0)
n_noise       = (labels_dbscan == -1).sum()
pct_noise     = n_noise / len(labels_dbscan) * 100

print(f"\n=== HASIL DBSCAN ===")
print(f"Cluster ditemukan : {n_clusters}")
print(f"Noise points      : {n_noise} ({pct_noise:.1f}%)")
print(f"Label distribusi  : {dict(zip(*np.unique(labels_dbscan, return_counts=True)))}")

# ============================================================
# STEP 6: EVALUASI
# ============================================================

# Silhouette hanya bisa dihitung jika ada minimal 2 cluster dan tidak semua noise
if n_clusters >= 2:
    # Hapus noise point untuk evaluasi (Silhouette tidak cocok untuk noise)
    mask_bukan_noise = labels_dbscan != -1
    sil  = silhouette_score(X_scaled[mask_bukan_noise], labels_dbscan[mask_bukan_noise])
    dbi  = davies_bouldin_score(X_scaled[mask_bukan_noise], labels_dbscan[mask_bukan_noise])
    print(f"\nSilhouette Score (tanpa noise) : {sil:.4f}")
    print(f"Davies-Bouldin (tanpa noise)   : {dbi:.4f}")
else:
    print(f"\n⚠️  Kurang dari 2 cluster! Sesuaikan eps atau min_samples")

# ============================================================
# STEP 7: VISUALISASI HASIL
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# DBSCAN result
warna_unik = set(labels_dbscan)
cmap = plt.cm.get_cmap('tab10')

for label in sorted(warna_unik):
    mask = labels_dbscan == label
    if label == -1:
        # Noise = titik merah berbentuk X
        axes[0].scatter(X[mask, 0], X[mask, 1], c='red', marker='x',
                       s=80, linewidths=1.5, label='Noise (-1)', zorder=3)
    else:
        axes[0].scatter(X[mask, 0], X[mask, 1],
                       c=[cmap(label)], s=40, alpha=0.8,
                       label=f'Cluster {label}')

axes[0].set_title(f'DBSCAN (eps={model.eps}, min_samples={model.min_samples})\n'
                  f'✅ BERHASIL menangkap bentuk bulan sabit!', fontweight='bold')
axes[0].legend()

# Perbandingan K-Means vs DBSCAN
axes[1].scatter(X[:, 0], X[:, 1], c=labels_kmeans, cmap='Set1',
               s=40, alpha=0.8, label='K-Means')
axes[1].set_title('K-Means — ❌ Tidak bisa bentuk bulan sabit', fontweight='bold')

plt.suptitle('DBSCAN vs K-Means pada Data Non-Konveks', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('dbscan_vs_kmeans.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 8: PENGARUH PARAMETER — TUNING DEMO
# ============================================================

print("\n=== PENGARUH PARAMETER EPS ===")

fig, axes = plt.subplots(1, 4, figsize=(20, 4))

eps_values = [0.05, 0.15, 0.30, 0.60]  # dari terlalu kecil ke terlalu besar

for i, eps_val in enumerate(eps_values):
    db_temp = DBSCAN(eps=eps_val, min_samples=5).fit(X_scaled)
    lbl_temp = db_temp.labels_

    n_c = len(set(lbl_temp)) - (1 if -1 in lbl_temp else 0)
    n_n = (lbl_temp == -1).sum()

    # Plot
    for label in set(lbl_temp):
        mask = lbl_temp == label
        if label == -1:
            axes[i].scatter(X[mask, 0], X[mask, 1], c='red', marker='x', s=50)
        else:
            axes[i].scatter(X[mask, 0], X[mask, 1], c=[cmap(label)], s=30, alpha=0.8)

    axes[i].set_title(f'eps={eps_val}\n{n_c} cluster, {n_n} noise ({n_n/len(X)*100:.0f}%)', fontweight='bold')
    print(f"  eps={eps_val}: {n_c} cluster, {n_n} noise ({n_n/len(X)*100:.0f}%)")

plt.suptitle('Pengaruh eps terhadap Hasil DBSCAN', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('dbscan_eps_comparison.png', dpi=100, bbox_inches='tight')
plt.show()

print("\nINSIGHT:")
print("  eps terlalu kecil → banyak noise, banyak micro-cluster")
print("  eps optimal       → cluster bermakna, noise sedikit")
print("  eps terlalu besar → semua masuk 1 cluster besar")
print("\n  🔥 TRICK: Selalu mulai dari k-distance graph untuk estimasi eps awal!")
