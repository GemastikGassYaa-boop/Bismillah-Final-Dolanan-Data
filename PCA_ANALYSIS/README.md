# 📐 PCA ANALYSIS — Panduan Lengkap Principal Component Analysis

## Apa itu PCA?

**Principal Component Analysis (PCA)** adalah teknik matematika yang mengubah sekumpulan fitur yang berkorelasi menjadi sekumpulan fitur baru yang **tidak berkorelasi** (disebut *principal components*), diurutkan dari yang paling banyak menangkap informasi (variance) hingga paling sedikit.

**Analogi mudah:**  
Bayangkan kamu punya 20 foto objek 3D dari berbagai sudut. PCA seperti menemukan **sudut foto terbaik** — satu foto dari depan mungkin menangkap 80% informasi bentuk objek tersebut. Kamu tidak perlu semua 20 foto.

---

## 3 Peran PCA dalam Clustering

| Peran | Tujuan | Output |
|-------|--------|--------|
| **1. Reduksi Dimensi** | Kurangi jumlah fitur sebelum clustering | X (n_samples × n_components) |
| **2. Visualisasi 2D/3D** | Plot hasil cluster yang tidak bisa divisualisasi | Scatter plot 2D/3D |
| **3. Noise Reduction** | Buang komponen kecil yang hanya berisi noise | Data lebih "bersih" |

---

## Kapan WAJIB Pakai PCA vs Tidak Perlu

### ✅ WAJIB pakai PCA:
- Jumlah fitur **> 10** → curse of dimensionality
- Ada banyak fitur yang **berkorelasi tinggi** (|r| > 0.7)
- Perlu **visualisasi 2D/3D** hasil clustering
- Dataset memiliki banyak **noise** di fitur mentah
- Menggunakan algoritma yang sensitif terhadap dimensi tinggi (K-Means, GMM)

### ❌ Tidak perlu PCA:
- Jumlah fitur sedikit (≤ 5) dan sudah independent
- Interpretabilitas fitur asli sangat penting untuk presentasi
- Menggunakan DBSCAN/HDBSCAN (lebih robust terhadap dimensi tinggi)
- Waktu lomba sangat terbatas dan dataset kecil

---

## Decision Tree: Perlu PCA atau Tidak?

```
Jumlah fitur numerik?
├── ≤ 5 fitur
│   └── → Langsung clustering, skip PCA
│       → Tapi tetap gunakan PCA=2 untuk VISUALISASI
│
├── 6–15 fitur
│   ├── Ada korelasi tinggi? (|r| > 0.7)
│   │   └── YA → PCA DISARANKAN (reduksi ke 3–8 komponen)
│   └── Tidak ada korelasi → PCA opsional
│
└── > 15 fitur
    └── → PCA WAJIB
        └── Target: capture 80–90% variance
```

---

## ⚠️ Peringatan: PCA Mengubah Interpretabilitas!

```
Fitur asli: Age, Income, Spending_Score
    ↓ PCA
PC1 = 0.7*Age + 0.5*Income - 0.3*Spending
PC2 = -0.3*Age + 0.6*Income + 0.8*Spending

❌ "Cluster ini punya Income tinggi" → TIDAK BISA langsung bilang ini
✅ "Cluster ini dominan di PC1 yang dibentuk terutama oleh Age dan Income"
```

**Solusi untuk presentasi:** Setelah clustering di ruang PCA, kembalikan analisis ke fitur asli menggunakan tabel rata-rata per cluster.

---

## Alur Penggunaan yang Benar

```
Data Mentah
    ↓
StandardScaler  ← ⚠️ WAJIB! PCA sensitif terhadap skala
    ↓
PCA.fit_transform()
    ├── n=2  → untuk VISUALISASI (scatter plot)
    └── n=optimal → untuk CLUSTERING (80-90% variance)
         ↓
    K-Means / DBSCAN / GMM
         ↓
    Visualisasi di PCA 2D
         ↓
    Profiling di fitur ASLI (bukan komponen PCA)
```

---

## Isi Folder Ini

| Folder | Isi | Estimasi Waktu Belajar |
|--------|-----|------------------------|
| `01_konsep_dasar/` | Intuisi PCA, visualisasi geometri, explained variance | 30 menit |
| `02_pca_untuk_clustering/` | PCA + clustering terintegrasi, loadings plot | 45 menit |
| `03_menentukan_n_components/` | 4 metode pilih n, tabel perbandingan | 30 menit |
| `04_template_siap_pakai/` | Template lomba + `pca_utils.py` importable | 10 menit |

---

## Quick Reference

```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ── Langkah 1: Scale WAJIB ──
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Langkah 2: Tentukan n_components ──
pca_full = PCA()
pca_full.fit(X_scaled)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)
n_opt = np.argmax(cumvar >= 0.90) + 1  # 90% variance

# ── Langkah 3: Transform ──
pca = PCA(n_components=n_opt, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# ── Langkah 4: Visualisasi (selalu pakai n=2) ──
pca_viz = PCA(n_components=2, random_state=42)
X_viz = pca_viz.fit_transform(X_scaled)
```
