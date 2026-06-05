"""
K-Means Clustering — Script Lengkap dengan Komentar Edukatif
Dataset: Mall Customers (simulasi segmentasi customer retail)
"""

# ============================================================
# STEP 1: IMPORT LIBRARY
# Tujuan: Siapkan semua alat yang dibutuhkan sebelum mulai
# ============================================================

import pandas as pd          # manipulasi data tabular
import numpy as np           # operasi numerik dan array
import matplotlib.pyplot as plt  # plotting dasar
import seaborn as sns        # plotting statistik yang lebih cantik
from sklearn.cluster import KMeans  # algoritma K-Means dari scikit-learn
from sklearn.preprocessing import StandardScaler  # normalisasi fitur
from sklearn.decomposition import PCA  # reduksi dimensi untuk visualisasi
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (12, 5)
sns.set_theme(style='whitegrid')
np.random.seed(42)  # pastikan hasil reproduksibel

# ============================================================
# STEP 2: LOAD DAN EDA SINGKAT
# Tujuan: Pahami data sebelum langsung modelling
# ============================================================

# Buat dataset Mall Customers (simulasi)
# Ini representatif untuk data retail: ada segmen jelas berdasarkan income & spending
np.random.seed(42)
n = 200

# Buat 5 segmen customer yang berbeda (ini "ground truth" tersembunyi)
kelompok = {
    'hemat_rendah'  : {'income': (20, 40),  'spending': (10, 30),  'n': 40},
    'hemat_tinggi'  : {'income': (60, 100), 'spending': (10, 30),  'n': 35},
    'standar'       : {'income': (40, 80),  'spending': (40, 70),  'n': 60},
    'royal_rendah'  : {'income': (20, 40),  'spending': (70, 100), 'n': 30},
    'royal_tinggi'  : {'income': (80, 130), 'spending': (70, 100), 'n': 35},
}

dfs = []
for nama, params in kelompok.items():
    df_temp = pd.DataFrame({
        'Annual_Income_k': np.random.uniform(*params['income'], params['n']),
        'Spending_Score' : np.random.uniform(*params['spending'], params['n']),
        'Age'            : np.random.normal(40, 12, params['n']).clip(18, 70),
        'true_label'     : nama  # hanya untuk referensi, tidak dipakai clustering!
    })
    dfs.append(df_temp)

df = pd.concat(dfs, ignore_index=True).drop('true_label', axis=1)
df['Annual_Income_k'] = df['Annual_Income_k'].round(0).astype(int)
df['Spending_Score']  = df['Spending_Score'].round(0).astype(int)
df['Age']             = df['Age'].round(0).astype(int)

print("=== EDA SINGKAT ===")
print(f"Shape: {df.shape}")
print(df.describe())
print(f"\nMissing: {df.isnull().sum().sum()}")
print(f"Skewness:\n{df.skew().round(3)}")

# ============================================================
# STEP 3: PREPROCESSING
# Tujuan: K-Means WAJIB di-scale karena berbasis jarak Euclidean
# Tanpa scaling, fitur dengan satuan besar (income) akan mendominasi
# ============================================================

# Pilih fitur untuk clustering (drop ID atau kolom non-informatif)
fitur_clustering = ['Annual_Income_k', 'Spending_Score']

# StandardScaler: ubah tiap fitur menjadi mean=0, std=1
# Ini memastikan semua fitur punya kontribusi yang setara terhadap jarak
scaler = StandardScaler()

# fit: pelajari mean dan std dari data training
# transform: terapkan normalisasi
X = scaler.fit_transform(df[fitur_clustering])

print("\n=== SETELAH SCALING ===")
print(f"Mean: {X.mean(axis=0).round(4)}")  # harus mendekati 0
print(f"Std : {X.std(axis=0).round(4)}")   # harus mendekati 1

# ============================================================
# STEP 4: MENENTUKAN K OPTIMAL
# Tujuan: K-Means butuh k ditentukan manual — gunakan 2 metode!
# ============================================================

print("\n=== MENCARI K OPTIMAL ===")

k_range = range(2, 11)   # coba k dari 2 sampai 10
inertia_list   = []       # inertia = total within-cluster sum of squares
silhouette_list = []      # silhouette score

for k in k_range:
    # Fit K-Means dengan k tertentu
    km = KMeans(
        n_clusters=k,
        init='k-means++',   # inisialisasi lebih stabil dari 'random'
        n_init=10,          # ulang 10 kali dengan inisialisasi beda, ambil terbaik
        random_state=42
    )
    labels = km.fit_predict(X)

    inertia_list.append(km.inertia_)  # inertia makin kecil seiring k naik

    # Silhouette membutuhkan minimal 2 cluster dan tidak semua sama
    if len(set(labels)) > 1:
        sil = silhouette_score(X, labels)
        silhouette_list.append(sil)
    else:
        silhouette_list.append(-1)

    print(f"  k={k}: inertia={km.inertia_:.1f}, silhouette={silhouette_list[-1]:.4f}")

# Plot Elbow dan Silhouette
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Elbow Plot
axes[0].plot(list(k_range), inertia_list, 'bo-', linewidth=2, markersize=8)
axes[0].set_xlabel('Jumlah Cluster (k)')
axes[0].set_ylabel('Inertia (Within-Cluster SS)')
axes[0].set_title('Elbow Method\n(Cari titik "siku" — penurunan melambat)', fontweight='bold')
axes[0].axvline(x=5, color='red', linestyle='--', alpha=0.5, label='k=5 (kandidat)')
axes[0].legend()

# Silhouette Plot
axes[1].plot(list(k_range), silhouette_list, 'go-', linewidth=2, markersize=8)
axes[1].set_xlabel('Jumlah Cluster (k)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Score\n(Makin tinggi makin baik)', fontweight='bold')
k_best_sil = list(k_range)[silhouette_list.index(max(silhouette_list))]
axes[1].axvline(x=k_best_sil, color='red', linestyle='--', alpha=0.5, label=f'k={k_best_sil} (terbaik)')
axes[1].legend()

plt.suptitle('Menentukan K Optimal', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('kmeans_elbow_silhouette.png', dpi=100, bbox_inches='tight')
plt.show()

print(f"\nK terbaik berdasarkan Silhouette: k={k_best_sil}")

# ============================================================
# STEP 5: TRAINING MODEL FINAL
# Tujuan: Fit K-Means dengan k optimal yang sudah dipilih
# ============================================================

K_OPTIMAL = 5  # ⭐ TUNING: sesuaikan berdasarkan Elbow + Silhouette di atas

# --- Inisialisasi Model ---
# n_clusters  : ⭐ TUNING WAJIB | jumlah cluster, coba range 2-10
# init        : 'k-means++' jauh lebih stabil dari 'random'
# n_init      : ⭐ TUNING | berapa kali ulang dengan inisialisasi beda
#               makin tinggi makin stabil tapi lambat — 10-50 biasanya cukup
# max_iter    : ℹ️ INFO | batas iterasi, default 300 biasanya cukup
# random_state: ⚠️ PERHATIKAN | set angka tetap untuk reproduksibilitas!
model = KMeans(
    n_clusters=K_OPTIMAL,
    init='k-means++',      # ⭐ TUNING: 'k-means++' hampir selalu lebih baik dari 'random'
    n_init=20,             # ⭐ TUNING: naikkan ke 20-50 jika hasil tidak konsisten
    max_iter=300,          # ℹ️ INFO: batas iterasi konvergensi
    random_state=42        # ⚠️ PERHATIKAN: WAJIB set untuk hasil reproduksibel
)

# fit_predict: sekaligus fit model dan assign label cluster ke setiap titik data
labels = model.fit_predict(X)

# Tambah label cluster ke DataFrame asli
df['cluster'] = labels

print(f"\n=== MODEL FINAL (k={K_OPTIMAL}) ===")
print(f"Inertia: {model.inertia_:.2f}")
print(f"Iterasi konvergensi: {model.n_iter_}")
print(f"\nJumlah anggota per cluster:")
print(df['cluster'].value_counts().sort_index())

# ============================================================
# STEP 6: EVALUASI MULTI-METRIK
# Tujuan: Tidak cukup satu metrik — gunakan minimal 3!
# ============================================================

# Silhouette Score: seberapa baik tiap titik berada di cluster sendiri
# Range: -1 sampai 1 | Makin tinggi makin baik | > 0.5 = bagus
sil  = silhouette_score(X, labels)

# Davies-Bouldin Index: rata-rata kemiripan tiap cluster dengan cluster terdekatnya
# Range: >= 0 | Makin KECIL makin baik | < 1 = bagus
dbi  = davies_bouldin_score(X, labels)

# Calinski-Harabasz Score: rasio dispersi antar-cluster vs dalam-cluster
# Range: >= 0 | Makin BESAR makin baik
chi  = calinski_harabasz_score(X, labels)

print(f"\n=== EVALUASI METRIK ===")
print(f"Silhouette Score     : {sil:.4f}  (target: > 0.5)")
print(f"Davies-Bouldin Index : {dbi:.4f}  (target: < 1.0)")
print(f"Calinski-Harabasz    : {chi:.4f}  (makin besar makin baik)")

# ============================================================
# STEP 7: VISUALISASI CLUSTER
# Tujuan: Cek visual apakah cluster masuk akal secara intuitif
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Pilih warna dan marker per cluster
warna = plt.cm.Set1(np.linspace(0, 0.9, K_OPTIMAL))

# Plot 1: Scatter original 2D (Annual Income vs Spending Score)
ax = axes[0]
for k_idx in range(K_OPTIMAL):
    mask = df['cluster'] == k_idx
    ax.scatter(
        df.loc[mask, 'Annual_Income_k'],
        df.loc[mask, 'Spending_Score'],
        c=[warna[k_idx]], label=f'Cluster {k_idx}',
        alpha=0.7, s=60
    )

# Tampilkan centroid (dalam skala asli — harus inverse_transform dulu!)
centroids_asli = scaler.inverse_transform(model.cluster_centers_)
ax.scatter(
    centroids_asli[:, 0], centroids_asli[:, 1],
    c='black', marker='X', s=200, zorder=5, label='Centroid'
)

ax.set_xlabel('Annual Income (k$)')
ax.set_ylabel('Spending Score')
ax.set_title(f'K-Means (k={K_OPTIMAL})\nAnnual Income vs Spending Score', fontweight='bold')
ax.legend()

# Plot 2: Dengan tambahan fitur Age (3D di-project ke 2D dengan warna)
ax2 = axes[1]
scatter = ax2.scatter(
    df['Annual_Income_k'], df['Spending_Score'],
    c=df['cluster'], cmap='Set1',
    s=df['Age'] * 1.5,  # ukuran titik = usia (lebih tua = lebih besar)
    alpha=0.7
)
ax2.set_xlabel('Annual Income (k$)')
ax2.set_ylabel('Spending Score')
ax2.set_title('Cluster + Usia (ukuran titik = usia)', fontweight='bold')
plt.colorbar(scatter, ax=ax2, label='Cluster')

plt.suptitle('Visualisasi Hasil K-Means Clustering', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('kmeans_clusters.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 8: CLUSTER PROFILING — INTERPRETASI HASIL
# Tujuan: Beri makna bisnis pada setiap cluster
# Ini adalah langkah TERPENTING — clustering tanpa interpretasi = tidak berguna!
# ============================================================

print("\n=== PROFIL TIAP CLUSTER ===")
profil = df.groupby('cluster')[fitur_clustering + ['Age']].agg(['mean', 'median', 'std']).round(2)
print(profil)

print("\n=== RINGKASAN PER CLUSTER ===")
ringkasan = df.groupby('cluster')[fitur_clustering + ['Age']].mean().round(1)

for idx, row in ringkasan.iterrows():
    income = row['Annual_Income_k']
    score  = row['Spending_Score']
    age    = row['Age']
    ukuran = (df['cluster'] == idx).sum()

    # Beri label berdasarkan income dan spending
    if income < 45 and score < 45:
        label = "💰 Hemat Ketat (Income rendah, spending rendah)"
    elif income > 65 and score < 45:
        label = "🏦 Investor (Income tinggi, tapi hemat)"
    elif income < 45 and score > 55:
        label = "🛍️ Konsumtif (Income rendah, spending tinggi)"
    elif income > 65 and score > 55:
        label = "👑 Premium (Income tinggi, spending tinggi)"
    else:
        label = "📊 Standar (Income & spending menengah)"

    print(f"\nCluster {idx} — {label}")
    print(f"  Income rata-rata : ${income:.0f}k")
    print(f"  Spending score   : {score:.0f}/100")
    print(f"  Usia rata-rata   : {age:.0f} tahun")
    print(f"  Jumlah anggota   : {ukuran} ({ukuran/len(df)*100:.1f}%)")
