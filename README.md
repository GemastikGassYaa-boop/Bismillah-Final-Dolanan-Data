# Dolanan Data NEXUS 2026 — Clustering Reference Kit

Repository komprehensif untuk persiapan kompetisi **segmentasi/clustering pada tabular data**.  
Berisi 12 metode clustering dari ML klasik hingga deep learning, lengkap dengan kode, notebook edukatif, dataset ringan, dan panduan keputusan.

---

## Struktur Folder

```
.
├── 00_EDA_PREPROCESSING/          ← Fondasi: EDA, preprocessing, feature engineering
│   ├── 01_statistik_deskriptif.ipynb
│   ├── 02_missing_value.ipynb
│   ├── 03_outlier.ipynb
│   ├── 04_distribusi.ipynb
│   ├── 05_korelasi.ipynb
│   ├── 06_konteks_data_guide.md   ← Domain: retail, asuransi, IoT, medis, dll.
│   ├── 07_alur_keputusan.md       ← Master decision tree: EDA → model
│   └── 08_feature_engineering.md  ← RFM, ratio, binning, cyclical encoding
│
├── ML_KLASIK/
│   ├── 01_KMeans/                 ← K-Means + Elbow + Silhouette
│   ├── 02_DBSCAN/                 ← DBSCAN + K-distance graph
│   ├── 03_GaussianMixture/        ← GMM + BIC/AIC + soft assignment
│   ├── 04_Agglomerative/          ← Agglomerative + dendrogram
│   ├── 05_HDBSCAN/                ← HDBSCAN + fallback sklearn
│   └── 06_KMedoids/               ← K-Medoids + fallback PAM manual
│
├── MODERN_APPROACH/
│   ├── 01_UMAP_plus_Clustering/   ← UMAP + KMeans/HDBSCAN pipeline
│   ├── 02_SpectralClustering/     ← Spectral + kernel RBF
│   └── 03_BisectingKMeans/        ← Bisecting K-Means vs KMeans
│
├── DL_RINGAN/
│   ├── 01_Autoencoder_Clustering/ ← AE + KMeans + fallback PCA
│   ├── 02_SOM_SelfOrganizingMap/  ← SOM + U-Matrix + fallback SimpleSOM
│   └── 03_VAE_Clustering/         ← VAE + KMeans (gunakan µ!) + fallback PCA
│
├── summary.csv                    ← Ringkasan semua metode dalam 1 tabel
├── JURNAL_REFERENSI.md            ← Paper + buku + resource online
├── PROGRESS.md                    ← Log pengerjaan
└── README.md                      ← File ini
```

Setiap folder metode berisi:
```
XX_NamaMetode/
├── README.md          ← Penjelasan konsep, tabel kelebihan/kekurangan, hyperparameter
├── model_script.py    ← Script lengkap siap jalan (berikan ke judge)
├── notebook.ipynb     ← Notebook edukatif dengan visualisasi step-by-step
└── dataset/
    └── data.csv       ← Dataset ringan (<500 baris, siap pakai)
```

---

## Quick Start: Pilih Metode

### Berdasarkan Karakteristik Data

| Kondisi Data | Rekomendasi Pertama | Alternatif |
|---|---|---|
| Cluster spherical, dataset besar | **K-Means** | BisectingKMeans |
| Ada noise / outlier signifikan | **DBSCAN** atau **HDBSCAN** | K-Medoids |
| Cluster overlapping / probabilistik | **GMM** | - |
| Butuh dendrogram / hierarki | **Agglomerative** | BisectingKMeans |
| Data high-dimensional (>10 fitur) | **UMAP + KMeans** | Autoencoder |
| Cluster ring / non-convex | **Spectral** | DBSCAN |
| Outlier banyak, butuh representatif nyata | **K-Medoids** | HDBSCAN |
| Dataset sangat besar + non-linear | **Autoencoder** | VAE |
| Ingin visualisasi topologi 2D | **SOM** | UMAP |
| Butuh generate data baru juga | **VAE** | Autoencoder |

### Decision Tree Cepat

```
Ada noise/outlier jelas?
├── Ya → DBSCAN / HDBSCAN
└── Tidak
    ├── High-dimensional (>10 fitur)?
    │   ├── Ya → UMAP + KMeans, atau Autoencoder
    │   └── Tidak
    │       ├── Cluster spherical + k bisa ditebak → K-Means
    │       ├── Cluster ring/kompleks → Spectral Clustering
    │       ├── Butuh probabilitas → GMM
    │       └── Butuh hierarki → Agglomerative
    └── Punya TF/Keras?
        ├── Ya → Autoencoder / VAE
        └── Tidak → SOM (SimpleSOM) atau UMAP
```

---

## Metrik Evaluasi

| Metrik | Interpretasi | Terbaik |
|--------|-------------|---------|
| **Silhouette Score** | Ukur separasi vs kohesi cluster | Mendekati 1.0 |
| **Davies-Bouldin Index** | Rata-rata kesamaan antar cluster | Mendekati 0 |
| **Calinski-Harabasz** | Rasio dispersi antar vs dalam cluster | Semakin besar |
| **BIC/AIC** | Untuk GMM: pilih jumlah komponen | Semakin kecil |
| **ARI** | Bandingkan dengan ground truth (jika ada) | Mendekati 1.0 |

**Tips**: Gunakan minimal 2 metrik. Silhouette Score paling umum, tapi bisa menyesatkan untuk cluster non-spherical.

---

## Preprocessing Wajib

```python
# 1. Cek dan tangani missing value
df.isnull().sum()

# 2. Outlier check (IQR rule of thumb)
Q1, Q3 = df[col].quantile([0.25, 0.75])
df = df[df[col].between(Q1 - 1.5*(Q3-Q1), Q3 + 1.5*(Q3-Q1))]

# 3. Log-transform untuk right-skewed
df_log[col] = np.log1p(df[col])   # untuk right-skewed

# 4. Scaling (WAJIB untuk semua metode distance-based!)
from sklearn.preprocessing import StandardScaler, MinMaxScaler
X = StandardScaler().fit_transform(df[fitur_cols])  # untuk KMeans, DBSCAN, dll.
X = MinMaxScaler().fit_transform(df_log[fitur_cols]) # untuk Autoencoder, VAE

# 5. Encode kategorik jika ada
df['Genre_enc'] = (df['Genre'] == 'Male').astype(float)
```

---

## Library yang Diperlukan

```bash
# Wajib (semua metode)
pip install scikit-learn pandas numpy matplotlib seaborn

# HDBSCAN (opsional, sklearn >= 1.3 sudah include)
pip install hdbscan

# K-Medoids (opsional, ada fallback manual)
pip install scikit-learn-extra

# UMAP (opsional, ada fallback PCA)
pip install umap-learn

# SOM (opsional, ada fallback SimpleSOM)
pip install minisom

# Deep Learning (opsional, ada fallback PCA)
pip install tensorflow
# ATAU
pip install keras
```

**Semua kode sudah dilengkapi fallback** — bisa jalan meski library opsional tidak tersedia!

---

## Tips Live Coding Kompetisi

### Template Cepat (< 5 menit)

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# 1. Load
df = pd.read_csv('data.csv')
fitur = ['col1', 'col2']  # ganti sesuai data

# 2. Scale
X = StandardScaler().fit_transform(df[fitur])

# 3. Pilih k
sil = [silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit_predict(X))
       for k in range(2, 9)]
k_opt = range(2, 9)[sil.index(max(sil))]

# 4. Train
labels = KMeans(k_opt, n_init=20, random_state=42).fit_predict(X)
df['cluster'] = labels

# 5. Evaluasi
print(f"Silhouette: {silhouette_score(X, labels):.4f}")

# 6. Profil
print(df.groupby('cluster')[fitur].mean().round(1))
```

### Tanda-tanda Harus Ganti Metode
- Silhouette < 0.25 → data mungkin tidak memiliki struktur cluster yang jelas, atau preprocessing belum tepat
- Semua data masuk 1 cluster → eps terlalu besar (DBSCAN) atau k=1 (K-Means)
- Noise > 30% dari data → DBSCAN eps terlalu kecil, naikkan eps atau turunkan min_samples

---

## Referensi Cepat: ⭐ = Tuning Wajib, ⚠️ = Perhatikan

| Metode | ⭐ Tuning Utama | ⚠️ Perhatikan |
|--------|----------------|---------------|
| K-Means | `n_clusters` | Scaling wajib, sensitif outlier |
| DBSCAN | `eps`, `min_samples` | K-distance graph untuk pilih eps |
| GMM | `n_components`, `covariance_type` | BIC/AIC untuk pilih n |
| Agglomerative | `n_clusters`, `linkage` | Ward paling umum |
| HDBSCAN | `min_cluster_size` | Noise = label -1 |
| K-Medoids | `n_clusters` | Lebih lambat dari K-Means |
| UMAP | `n_neighbors`, `min_dist` | Stochastic: set random_state |
| Spectral | `n_clusters`, `gamma` | Mahal untuk dataset besar |
| BisectingKMeans | `n_clusters`, `bisecting_strategy` | Lebih stabil dari K-Means |
| Autoencoder | Arsitektur, `latent_dim`, `epochs` | log1p + MinMaxScaler |
| SOM | `grid_size`, `sigma`, `epochs` | U-Matrix untuk baca batas cluster |
| VAE | `latent_dim`, `beta`, `epochs` | Gunakan µ (bukan z) untuk clustering |

---

*Dibuat untuk Dolanan Data NEXUS 2026 — Segmentasi & Clustering*
