"""
Self-Organizing Map (SOM) + Clustering
Dataset: Wine (13 fitur kimia, 178 baris, 3 kelas)
Implementasi: MiniSom (jika tersedia) atau SimpleSOM manual (numpy only)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
import warnings
warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')
np.random.seed(42)

# ============================================================
# STEP 1: COBA IMPORT MINISOM
# ============================================================

try:
    from minisom import MiniSom
    print("MiniSom tersedia ✅")
    USE_MINISOM = True
except ImportError:
    print("MiniSom tidak tersedia — pakai SimpleSOM manual (numpy only) ⚠️")
    USE_MINISOM = False

# ============================================================
# STEP 2: SIMPLE SOM MANUAL (fallback numpy-only)
# Dibuat sendiri agar tidak perlu library eksternal
# ============================================================

class SimpleSOM:
    """
    SOM sederhana yang diimplementasi dengan numpy murni.
    Tidak seoptimal MiniSom, tapi cukup untuk demonstrasi.
    """

    def __init__(self, grid_size=8, n_features=13,
                 sigma=1.0, learning_rate=0.5, random_state=42):
        self.grid_size = grid_size          # ukuran grid n×n
        self.n_features = n_features
        self.sigma_init = sigma             # radius neighborhood awal
        self.lr_init = learning_rate        # learning rate awal
        np.random.seed(random_state)

        # Inisialisasi weight (grid_size × grid_size × n_features)
        self.weights = np.random.randn(grid_size, grid_size, n_features)

        # Koordinat grid untuk hitung jarak antar neuron
        x, y = np.meshgrid(range(grid_size), range(grid_size))
        self.grid_coords = np.column_stack([x.ravel(), y.ravel()])  # (grid²,2)

    def _bmu(self, sample):
        """Cari Best Matching Unit = neuron dengan weight paling mirip sample."""
        diff = self.weights - sample  # (g,g,n_feat)
        dist = np.linalg.norm(diff, axis=2)  # (g,g) Euclidean distance
        return np.unravel_index(dist.argmin(), dist.shape)  # (row, col)

    def _neighborhood(self, bmu_row, bmu_col, sigma):
        """Gaussian neighborhood function — neuron dekat BMU update lebih banyak."""
        bmu_pos = np.array([bmu_col, bmu_row])
        distances = np.linalg.norm(self.grid_coords - bmu_pos, axis=1)
        influence = np.exp(-distances**2 / (2 * sigma**2))  # Gaussian
        return influence.reshape(self.grid_size, self.grid_size)

    def train(self, X, epochs=200, verbose=True):
        """Training SOM dengan decay sigma dan learning rate."""
        n_samples = len(X)
        quantization_errors = []

        for epoch in range(epochs):
            # Decay: sigma dan lr mengecil seiring epoch
            progress = epoch / epochs
            sigma = self.sigma_init * np.exp(-3 * progress)      # dari sigma → ~0
            lr = self.lr_init * np.exp(-3 * progress)            # dari lr → ~0

            # Shuffle dan iterasi semua sampel
            idx = np.random.permutation(n_samples)
            for i in idx:
                sample = X[i]
                bmu_r, bmu_c = self._bmu(sample)

                # Hitung pengaruh neighborhood
                h = self._neighborhood(bmu_r, bmu_c, sigma)  # (g,g)

                # Update weights: tarik mendekati sample
                # h[:,:,None] agar bisa broadcast ke (g,g,n_features)
                self.weights += lr * h[:, :, None] * (sample - self.weights)

            # Hitung quantization error tiap 10 epoch
            if (epoch + 1) % 10 == 0 or epoch == 0:
                qe = np.mean([np.linalg.norm(X[i] - self.weights[self._bmu(X[i])])
                              for i in range(min(100, n_samples))])
                quantization_errors.append((epoch + 1, qe))
                if verbose:
                    print(f"  Epoch {epoch+1:3d}/{epochs}: QE = {qe:.4f}", end='\r')

        if verbose:
            print()
        self.quantization_errors_ = quantization_errors
        return self

    def map_data(self, X):
        """Petakan setiap sampel ke koordinat BMU-nya."""
        coords = []
        for sample in X:
            r, c = self._bmu(sample)
            coords.append([c, r])   # (x=col, y=row)
        return np.array(coords)

    def umatrix(self):
        """Hitung U-Matrix: rata-rata jarak weight ke tetangga (untuk visualisasi batas cluster)."""
        g = self.grid_size
        u = np.zeros((g, g))
        for r in range(g):
            for c in range(g):
                neighbors = []
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < g and 0 <= nc < g:
                        d = np.linalg.norm(self.weights[r,c] - self.weights[nr,nc])
                        neighbors.append(d)
                u[r, c] = np.mean(neighbors) if neighbors else 0
        return u

# ============================================================
# STEP 3: LOAD DATA
# ============================================================

df = pd.read_csv('dataset/data.csv')
print(f"\nShape: {df.shape}")
print(df.head(3))

# Wine dataset: 13 fitur kimia, target = kelas anggur (1/2/3)
fitur_cols = [c for c in df.columns if c != 'target']
print(f"\nFitur ({len(fitur_cols)}): {fitur_cols}")
print(f"Target distribution: {df['target'].value_counts().to_dict()}")

# ============================================================
# STEP 4: PREPROCESSING
# ============================================================

# StandardScaler — WAJIB untuk SOM (semua fitur skala sama)
scaler = StandardScaler()
X = scaler.fit_transform(df[fitur_cols])
y_true = df['target'].values  # untuk evaluasi ARI

print(f"\nSetelah scaling: mean≈{X.mean():.2f}, std≈{X.std():.2f}")

# ============================================================
# STEP 5: TRAINING SOM
# ============================================================

# Rule of thumb: grid_size ≈ 5 * sqrt(n_samples)
# Untuk 178 sampel: 5 * sqrt(178) ≈ 67 → pilih 8×8=64 neuron
GRID_SIZE = 8   # ⭐ TUNING: coba 5-15
EPOCHS = 200    # ⭐ TUNING: lebih banyak = lebih stabil, lebih lama

print(f"\nTraining SOM {GRID_SIZE}×{GRID_SIZE} selama {EPOCHS} epoch...")

if USE_MINISOM:
    # MiniSom
    som = MiniSom(
        x=GRID_SIZE, y=GRID_SIZE,
        input_len=X.shape[1],
        sigma=1.0,            # ⭐ TUNING: radius neighborhood awal
        learning_rate=0.5,    # ⭐ TUNING: kecepatan belajar
        random_seed=42
    )
    som.random_weights_init(X)
    som.train(X, num_iteration=EPOCHS * len(X), verbose=False)
    print("MiniSom training selesai ✅")

    # Petakan data ke koordinat BMU
    bmu_coords = np.array([som.winner(x) for x in X])  # (n, 2)

    # U-matrix
    u_matrix = som.distance_map()

else:
    # SimpleSOM manual
    som = SimpleSOM(
        grid_size=GRID_SIZE,
        n_features=X.shape[1],
        sigma=1.0,
        learning_rate=0.5,
        random_state=42
    )
    som.train(X, epochs=EPOCHS, verbose=True)
    print("SimpleSOM training selesai ✅")

    bmu_coords = som.map_data(X)   # (n, 2)
    u_matrix = som.umatrix()

print(f"\nBMU coordinates shape: {bmu_coords.shape}")

# ============================================================
# STEP 6: CLUSTERING DI SOM SPACE
# ============================================================

# Cluster di koordinat BMU (2D space)
k_range = range(2, 8)
sil_scores = []

for k in k_range:
    km_test = KMeans(n_clusters=k, n_init=10, random_state=42)
    lbl = km_test.fit_predict(bmu_coords)
    sil_scores.append(silhouette_score(bmu_coords, lbl))

k_opt = list(k_range)[sil_scores.index(max(sil_scores))]
print(f"\nk optimal di SOM space: {k_opt}")

# Final clustering
kmeans = KMeans(n_clusters=k_opt, n_init=20, random_state=42)
labels = kmeans.fit_predict(bmu_coords)
df['cluster'] = labels

# ============================================================
# STEP 7: EVALUASI
# ============================================================

sil = silhouette_score(bmu_coords, labels)
dbi = davies_bouldin_score(bmu_coords, labels)
chi = calinski_harabasz_score(bmu_coords, labels)
ari = adjusted_rand_score(y_true, labels)  # bandingkan vs label asli

print(f"\n=== EVALUASI ===")
print(f"Silhouette Score     : {sil:.4f}")
print(f"Davies-Bouldin Index : {dbi:.4f}")
print(f"Calinski-Harabasz    : {chi:.4f}")
print(f"ARI vs True Labels   : {ari:.4f}  (1.0 = sempurna, 0 = random)")

# ============================================================
# STEP 8: VISUALISASI
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# --- Plot 1: U-Matrix (peta topologi SOM) ---
im = axes[0].imshow(u_matrix, cmap='bone_r', interpolation='nearest')
plt.colorbar(im, ax=axes[0])
axes[0].set_title(f'U-Matrix ({GRID_SIZE}×{GRID_SIZE} SOM)\n(gelap = batas cluster)', fontweight='bold')
axes[0].set_xlabel('Kolom'); axes[0].set_ylabel('Baris')

# --- Plot 2: Hit Map dengan warna cluster ---
warna = plt.cm.Set1(np.linspace(0, 0.9, k_opt))
hit_map = np.full((GRID_SIZE, GRID_SIZE), -1, dtype=float)

for i, (coord, lbl) in enumerate(zip(bmu_coords, labels)):
    r, c = int(coord[1]), int(coord[0])
    hit_map[r, c] = lbl

axes[1].imshow(hit_map, cmap='Set1', vmin=0, vmax=k_opt-1,
               interpolation='nearest', alpha=0.7)
# Tandai posisi setiap titik
for i, (coord, lbl) in enumerate(zip(bmu_coords, labels)):
    axes[1].scatter(coord[0], coord[1],
                    color=warna[lbl], s=30, alpha=0.6, edgecolors='gray', linewidths=0.5)
axes[1].set_title(f'Sebaran Data di SOM Grid\nk={k_opt}', fontweight='bold')
axes[1].set_xlabel('Kolom'); axes[1].set_ylabel('Baris')

# --- Plot 3: PCA 2D dari data original ---
X_pca = PCA(n_components=2, random_state=42).fit_transform(X)
for k in range(k_opt):
    mask = labels == k
    axes[2].scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=[warna[k]], s=50, alpha=0.8, label=f'C{k}')
axes[2].set_title(f'Data Asli (PCA 2D)\nk={k_opt}, Sil={sil:.4f}', fontweight='bold')
axes[2].legend(fontsize=8)

plt.suptitle('SOM Self-Organizing Map — Wine Dataset', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('som_visualization.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 9: PERBANDINGAN SOM vs K-MEANS BIASA
# ============================================================

# K-Means langsung di raw data
labels_km = KMeans(n_clusters=k_opt, n_init=20, random_state=42).fit_predict(X)
sil_km = silhouette_score(X, labels_km)
ari_km = adjusted_rand_score(y_true, labels_km)

print(f"\n{'Metrik':<25} {'SOM + KMeans':>14} {'KMeans Raw':>12}")
print("-" * 53)
print(f"{'Silhouette Score':<25} {sil:>14.4f} {sil_km:>12.4f}")
print(f"{'DBI':<25} {dbi:>14.4f} {davies_bouldin_score(X, labels_km):>12.4f}")
print(f"{'ARI vs True Labels':<25} {ari:>14.4f} {ari_km:>12.4f}")

# ============================================================
# STEP 10: PROFILING CLUSTER
# ============================================================

print(f"\n=== PROFIL CLUSTER (nilai asli, distandarisasi) ===")
print(df.groupby('cluster')[fitur_cols].mean().round(2))
