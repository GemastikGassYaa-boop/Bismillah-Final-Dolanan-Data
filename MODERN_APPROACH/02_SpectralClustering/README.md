# Spectral Clustering

## Cara Kerja (Intuitif)

Spectral Clustering menggunakan **teori grafik** untuk menemukan cluster.
Alih-alih bekerja langsung di ruang fitur asli, Spectral Clustering:

1. **Bangun graph**: Setiap titik data = node; edge = kemiripan (similarity) antar titik
2. **Hitung Laplacian matrix** dari graph ini
3. **Ambil eigenvectors** dari Laplacian (= "spectral embedding")
4. **Cluster di ruang eigen** dengan K-Means

**Kenapa ini kuat?**
Graph Laplacian secara alami menangkap struktur **topologis** data.
Titik-titik yang terhubung kuat di graph akan menjadi satu cluster,
bahkan jika secara Euclidean mereka "melingkari" cluster lain.

**Analogi**: Bayangkan cincin dalam cincin (make_circles).
K-Means tidak bisa memisahkan — kedua cincin punya centroid yang sama.
Spectral Clustering membangun graph, lalu menemukan bahwa cincin dalam dan luar adalah dua "komunitas" berbeda.

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Cluster non-konveks | Lingkaran, cincin, dan bentuk kompleks apapun |
| ✅ Berbasis kemiripan | Bisa pakai kernel similarity (RBF, dll.) |
| ✅ Solid secara teori | Akar dari teori grafik dan algebra linear |
| ❌ Mahal komputasi | O(n³) untuk eigendecomposition — lambat untuk data besar |
| ❌ Harus tentukan k | Sama seperti K-Means |
| ❌ Sensitif terhadap affinity matrix | Pilihan kernel dan gamma sangat pengaruhi hasil |
| ❌ Tidak skalabel | Tidak cocok untuk > 10.000 baris |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | ✅ WAJIB | Affinity matrix berbasis jarak |
| **Handling outlier** | Disarankan | Outlier bisa menciptakan isolated node |
| **Handling missing** | ✅ WAJIB | Impute dulu |
| **Dimensi tinggi** | ❌ Avoid | PCA dulu jika > 20 fitur |

---

## Hyperparameter Tuning

| Parameter | Default | Range | Efek | Metrik |
|-----------|---------|-------|------|--------|
| `n_clusters` | 8 | 2 – 15 | Jumlah cluster | Silhouette |
| `affinity` | 'rbf' | 'rbf'/'nearest_neighbors'/'precomputed' | Cara buat similarity matrix | Silhouette |
| `gamma` | 1.0 | 0.1 – 10 | Lebar kernel RBF (jika affinity='rbf') | Silhouette |
| `n_neighbors` | 10 | 5 – 30 | Untuk affinity='nearest_neighbors' | – |
| `assign_labels` | 'kmeans' | 'kmeans'/'discretize' | Cara assign di embedding | – |
| `n_components` | n_clusters | – | Dimensi embedding spektral | – |

### Panduan `affinity`:
- `'rbf'`: default, smooth, butuh tuning gamma
- `'nearest_neighbors'`: sparse graph, lebih skalabel, butuh tuning n_neighbors
- `'precomputed'`: pakai custom similarity matrix (paling fleksibel)

---

## Kapan Spectral vs DBSCAN?

| Situasi | Rekomendasi |
|---------|-------------|
| Cluster cincin/lingkaran | Spectral atau DBSCAN keduanya bagus |
| Ada noise signifikan | DBSCAN lebih baik (Spectral tidak handle noise) |
| Dataset > 5000 baris | DBSCAN/HDBSCAN lebih skalabel |
| Butuh kecepatan | DBSCAN lebih cepat |
| Bentuk sangat kompleks (manifold) | Spectral lebih kokoh secara teori |

---

## Referensi

- **Paper**: Ng, A., Jordan, M., & Weiss, Y. (2002). "On spectral clustering: Analysis and an algorithm." *NIPS*, 849–856.
- **Implementasi**: [scikit-learn SpectralClustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html)
