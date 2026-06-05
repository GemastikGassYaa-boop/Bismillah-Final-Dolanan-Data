# DBSCAN — Density-Based Spatial Clustering

## Cara Kerja (Intuitif)

DBSCAN melihat data dari perspektif **kepadatan (density)**.
Ide utamanya: cluster adalah wilayah padat yang dipisahkan oleh wilayah jarang.

**Tiga jenis titik:**
1. **Core point**: titik yang punya minimal `min_samples` tetangga dalam radius `eps`
2. **Border point**: titik yang ada dalam radius `eps` dari core point, tapi tetangganya < `min_samples`
3. **Noise point (outlier)**: titik yang tidak bisa dijangkau dari core point manapun → label -1

**Proses:**
1. Untuk tiap core point, bentuk cluster dari semua titik yang terhubung secara density
2. Border point dimasukkan cluster core point terdekat
3. Noise point dibiarkan sebagai -1 (outlier)

**Kelebihan BESAR**: DBSCAN **tidak perlu tahu jumlah cluster sebelumnya!**

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Tidak perlu tentukan k | Cluster terbentuk otomatis berdasarkan densitas |
| ✅ Bisa deteksi cluster non-konveks | Bulan sabit, cincin, bentuk arbitrer |
| ✅ Handle outlier otomatis | Label -1 = noise, tidak memaksakan outlier masuk cluster |
| ✅ Robust terhadap outlier | Outlier tidak merusak centroid (tidak ada centroid) |
| ❌ Sensitif terhadap eps dan min_samples | Tuning parameter kritis dan sulit |
| ❌ Sulit dengan density yang bervariasi | Cluster padat dan jarang tidak bisa di-handle sama baiknya |
| ❌ Tidak efektif di dimensi tinggi | Jarak Euclidean kurang bermakna di high-dim |
| ❌ Tidak ada representasi cluster | Tidak ada centroid — interpretasi lewat profiling |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | ✅ WAJIB | eps dalam satuan jarak — tanpa scaling eps tidak bermakna |
| **Handling outlier** | ❌ Tidak perlu | DBSCAN otomatis handle outlier sebagai noise (-1) |
| **Handling missing** | ✅ WAJIB | Impute dulu sebelum clustering |
| **Encoding kategorikal** | ✅ WAJIB | Numerik untuk jarak Euclidean |
| **Reduksi dimensi** | Disarankan | Jika > 10 fitur, PCA/UMAP membantu; eps lebih bermakna |

---

## Hyperparameter Tuning

| Parameter | Default | Range Rekomendasi | Efek Dinaikkan | Efek Diturunkan | Metrik Evaluasi |
|-----------|---------|-------------------|----------------|-----------------|-----------------|
| `eps` (ε) | 0.5 | 0.1 – 2.0 | Cluster lebih besar, lebih sedikit noise | Cluster lebih kecil, lebih banyak noise | Silhouette, % noise |
| `min_samples` | 5 | 2 – 20 | Cluster lebih padat/ketat, lebih banyak noise | Cluster lebih longgar | % noise, n_clusters |
| `metric` | 'euclidean' | 'euclidean'/'manhattan' | – | – | Konteks data |
| `algorithm` | 'auto' | 'auto'/'ball_tree'/'kd_tree' | – | – | Kecepatan |

### Cara Mencari eps Optimal:
```python
from sklearn.neighbors import NearestNeighbors
import numpy as np

# Hitung jarak ke tetangga ke-min_samples terdekat
nbrs = NearestNeighbors(n_neighbors=min_samples).fit(X)
distances, _ = nbrs.kneighbors(X)
distances = np.sort(distances[:, -1])  # ambil jarak terjauh per titik

# Plot k-distance graph
# Cari "elbow" — titik di mana jarak melonjak tiba-tiba
# Titik siku = nilai eps yang baik
plt.plot(distances)
plt.ylabel('eps')
plt.title('K-Distance Graph (cari elbow)')
plt.show()
```

---

## Karakteristik Data yang COCOK

- Data dengan cluster berbentuk **non-konveks** (bulan sabit, cincin, spiral)
- Dataset yang punya outlier/noise yang bermakna ingin dipisahkan
- **Anomaly detection** — titik -1 adalah anomali
- Data dengan densitas cluster yang relatif seragam
- Data medium (ratusan hingga puluhan ribu baris)

## Karakteristik Data yang TIDAK COCOK

- Data dengan density cluster yang sangat bervariasi antar cluster (pakai HDBSCAN)
- Data high-dimensional (> 20 fitur tanpa reduksi)
- Dataset sangat besar (> 100k baris — lambat, pakai HDBSCAN atau algoritma approximate)
- Ketika semua titik harus masuk cluster (tidak boleh ada noise)

---

## Referensi

- **Paper Original**: Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). "A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise." *KDD-96 Proceedings*, 226–231.
- **Implementasi**: [scikit-learn DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html)
- **GitHub**: [jakevdp/PythonDataScienceHandbook](https://github.com/jakevdp/PythonDataScienceHandbook) — Chapter 5
