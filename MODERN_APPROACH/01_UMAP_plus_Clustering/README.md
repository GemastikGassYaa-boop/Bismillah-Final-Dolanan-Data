# UMAP + Clustering

## Cara Kerja (Intuitif)

UMAP (Uniform Manifold Approximation and Projection) adalah algoritma **reduksi dimensi non-linear**
yang sangat efektif untuk memproyeksikan data high-dimensional ke 2D atau 3D,
sambil **mempertahankan struktur lokal DAN global** dari data.

**Kenapa UMAP sebelum Clustering?**
Di data high-dimensional (mis: Digits dengan 64 fitur), jarak Euclidean kehilangan maknanya
(curse of dimensionality). UMAP mengompresi dimensi tinggi ke ruang 2D-10D yang **lebih bermakna**,
sehingga K-Means atau HDBSCAN di atas UMAP jauh lebih efektif.

**UMAP vs PCA:**
| | PCA | UMAP |
|--|-----|------|
| Jenis reduksi | Linear | Non-linear |
| Preservasi | Varians global | Struktur lokal + global |
| Kecepatan | Sangat cepat | Cepat (tapi lebih lambat dari PCA) |
| Interpretasi | Komponen = kombinasi fitur | Tidak ada interpretasi langsung |
| Untuk clustering | Baik | Sangat baik |

**Pipeline yang direkomendasikan:**
```
Data → StandardScaler → UMAP (2D atau 10D) → K-Means / HDBSCAN
```

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Non-linear | Tangkap struktur kompleks yang PCA tidak bisa |
| ✅ Preservasi lokal+global | Cluster yang terpisah di high-dim tetap terpisah |
| ✅ Cepat | Jauh lebih cepat dari t-SNE untuk dataset besar |
| ✅ Bisa untuk clustering | Embed ke N-dim (bukan hanya 2D) untuk clustering |
| ❌ Non-deterministic | Perlu `random_state` untuk reproduksibilitas |
| ❌ Butuh tuning | `n_neighbors` dan `min_dist` pengaruhi hasil signifikan |
| ❌ Interpretasi sulit | Dimensi UMAP tidak punya makna fitur asli |
| ❌ Butuh library tambahan | `pip install umap-learn` |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | ✅ WAJIB | UMAP sensitif terhadap skala |
| **Handling missing** | ✅ WAJIB | Tidak bisa NaN |
| **Handling outlier** | Disarankan | Outlier ekstrem bisa distorsi embedding |
| **Encoding kategorikal** | ✅ WAJIB | Numerik untuk jarak |
| **Reduksi awal (PCA)** | Opsional | PCA ke 50 dim dulu jika > 200 fitur |

---

## Hyperparameter UMAP

| Parameter | Default | Range | Efek Dinaikkan | Efek Diturunkan |
|-----------|---------|-------|----------------|-----------------|
| `n_neighbors` | 15 | 5 – 50 | Lebih global, smooth | Lebih lokal, cluster ketat |
| `min_dist` | 0.1 | 0.0 – 0.99 | Titik lebih tersebar | Titik lebih kompak |
| `n_components` | 2 | 2 – 20 | Lebih info, tapi sulit visualisasi | Lebih mudah divisualisasi |
| `metric` | 'euclidean' | 'euclidean'/'cosine'/'correlation' | – | – |
| `random_state` | None | 42 | – | – |

**Panduan praktis:**
- `n_neighbors` kecil (5-10): struktur lokal detail, cocok untuk banyak cluster kecil
- `n_neighbors` besar (30-50): struktur global, cocok untuk cluster besar
- `min_dist=0`: cluster sangat kompak (bagus untuk clustering)
- `min_dist=0.5`: cluster tersebar (bagus untuk visualisasi)

---

## Instalasi

```bash
pip install umap-learn
```

---

## Karakteristik Data yang COCOK

- Data **high-dimensional** (> 20 fitur) seperti gambar, teks embedding, genomic
- Ketika PCA tidak cukup (struktur non-linear)
- Visualisasi eksplorasi cluster sebelum analisis formal
- UMAP → HDBSCAN: pipeline terkuat untuk kompleks, noisy data

## Karakteristik Data yang TIDAK COCOK

- Data rendah dimensi (2-5 fitur) — langsung clustering, tidak perlu UMAP
- Ketika interpretabilitas fitur penting — UMAP menghilangkan makna fitur

---

## Referensi

- **Paper**: McInnes, L., Healy, J., & Melville, J. (2018). "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction." *arXiv:1802.03426*.
- **Dokumentasi**: [umap-learn.readthedocs.io](https://umap-learn.readthedocs.io)
- **GitHub**: [lmcinnes/umap](https://github.com/lmcinnes/umap)
