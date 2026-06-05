# Self-Organizing Map (SOM) + Clustering

## Apa itu SOM?

Self-Organizing Map adalah **neural network tanpa supervised learning** yang memetakan data berdimensi tinggi ke grid 2D (biasanya persegi) sambil mempertahankan **topological structure** (data yang mirip → posisi grid yang berdekatan).

```
Data (13D)
    ↓
SOM Grid (10×10 = 100 neuron)   ← setiap neuron punya weight vector 13D
    ↓
Setiap data dipetakan ke 1 neuron (BMU = Best Matching Unit)
    ↓
Cluster: grup neuron berdekatan yang sering menang
```

**Kenapa SOM untuk Clustering?**
- Visualisasi topological yang intuitif
- Cluster tidak perlu spherical (berbeda dengan K-Means)
- Preservasi neighborhood: cluster yang berdekatan = data yang mirip

---

## Cara Kerja SOM

1. **Inisialisasi**: setiap neuron di-assign weight vector random
2. **Training** (per epoch, per sample):
   - Cari **BMU** (Best Matching Unit) = neuron dengan weight paling mirip sample
   - Update BMU dan tetangganya: tarik weight mendekati sample
   - Radius tetangga mengecil seiring waktu (dari setengah grid → kecil)
3. **Setelah training**: setiap sampel dipetakan ke 1 neuron
4. **Clustering**: K-Means / Agglomerative di koordinat neuron

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Topological preservation | Cluster yang berdekatan = data serupa |
| ✅ Visualisasi intuitif | U-Matrix, Component Planes |
| ✅ Tidak perlu k | Jumlah cluster ditentukan setelah training |
| ✅ Tidak butuh TF/Keras berat | Bisa diimplementasi dengan numpy |
| ❌ Grid size = hyperparameter | Perlu coba beberapa ukuran |
| ❌ Training lebih lama dari K-Means | O(n × epochs × grid_size) |
| ❌ Sulit untuk data sparse | |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | ✅ WAJIB (StandardScaler/MinMax) | Semua fitur harus skala sama |
| **Handling missing** | ✅ WAJIB | NaN rusak BMU calculation |
| **Dimensionality reduction** | Tidak perlu | SOM sudah handle high-D |

---

## Hyperparameter Utama

| Parameter | Nilai Umum | Efek |
|-----------|------------|------|
| `grid_size` (n×n) | 5×5 ~ 15×15 | Makin besar = lebih granular |
| `sigma` (radius awal) | 0.3 ~ 1.0 | Radius neighborhood awal |
| `learning_rate` | 0.3 ~ 0.7 | Kecepatan belajar |
| `epochs` | 100 ~ 500 | Makin banyak = makin stabil |

**Aturan rule-of-thumb grid size**: `n ≈ 5 × √(N_samples)`  
Untuk 178 sampel: `n ≈ 5 × √178 ≈ 67 neuron → grid 8×8`

---

## Pipeline

```python
# 1. Init SOM
som = SimpleSOM(grid_size=8, n_features=13)

# 2. Train
som.train(X, epochs=200)

# 3. Petakan data ke BMU coordinates
bmu_coords = som.map_data(X)  # (n_samples, 2)

# 4. Cluster di coordinate space
labels = KMeans(k).fit_predict(bmu_coords)
```

---

## Visualisasi SOM

- **U-Matrix**: plot jarak antar neuron tetangga (warna gelap = batas cluster)
- **Hit Map**: berapa banyak sampel yang jatuh ke tiap neuron
- **Component Plane**: nilai weight tiap neuron untuk 1 fitur spesifik

---

## Referensi

- **Kohonen, T.** (1982). "Self-organized formation of topologically correct feature maps." *Biological Cybernetics*.
- **MiniSom**: library SOM ringan untuk Python — `pip install minisom`
- **GitHub**: [JustGlowing/minisom](https://github.com/JustGlowing/minisom)
