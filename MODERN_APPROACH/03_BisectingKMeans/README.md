# Bisecting K-Means

## Cara Kerja (Intuitif)

Bisecting K-Means adalah hibrid antara **K-Means** dan **Hierarchical Clustering**.
Alih-alih membagi data sekaligus ke k cluster (seperti K-Means biasa),
Bisecting K-Means membagi **satu cluster ke dua** secara berulang:

1. Mulai dengan 1 cluster (semua data)
2. Pilih cluster terbesar (atau yang punya inertia terbesar)
3. **Bisect** (bagi menjadi 2) menggunakan K-Means(k=2)
4. Ulangi langkah 2-3 hingga total cluster = k yang diinginkan

**Keunggulan vs K-Means biasa:**
- Lebih stabil — tidak sensitif terhadap inisialisasi awal
- Hierarchical nature — bisa lihat bagaimana cluster "dipecah"
- Lebih cepat dari Agglomerative untuk k besar

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Lebih stabil dari K-Means | Pembagian berurutan → hasil lebih konsisten |
| ✅ Lebih skalabel dari Agglomerative | O(n log k) vs O(n²) |
| ✅ Hierarchical insight | Bisa trace bagaimana cluster terbentuk |
| ✅ Tersedia di sklearn | Tidak butuh library tambahan |
| ❌ Tetap butuh tentukan k | Sama seperti K-Means |
| ❌ Greedy | Pembagian tidak bisa dibatalkan |
| ❌ Cluster akhirnya tetap spherical | Inherited dari K-Means(k=2) di setiap bisect |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | ✅ WAJIB | Sama seperti K-Means |
| **Handling outlier** | Disarankan | Outlier mempengaruhi bisection |
| **Handling missing** | ✅ WAJIB | Impute dulu |
| **Encoding kategorikal** | ✅ WAJIB | One-hot encoding |

---

## Hyperparameter Tuning

| Parameter | Default | Range | Efek | Metrik |
|-----------|---------|-------|------|--------|
| `n_clusters` | 8 | 2 – 20 | Jumlah cluster akhir | Silhouette, Elbow |
| `init` | 'k-means++' | 'k-means++'/'random' | Inisialisasi tiap bisect | Inertia |
| `n_init` | 1 | 1 – 10 | Stabilitas tiap bisect | Inertia consistency |
| `max_iter` | 300 | 100 – 500 | Konvergensi per bisect | – |
| `bisecting_strategy` | 'biggest_inertia' | 'biggest_inertia'/'largest_cluster' | Cluster mana yang di-bisect | – |

### `bisecting_strategy`:
- `'biggest_inertia'`: bisect cluster dengan inertia terbesar (spread terbesar) — **default, biasanya lebih baik**
- `'largest_cluster'`: bisect cluster dengan anggota terbanyak

---

## K-Means vs Bisecting K-Means vs Agglomerative

| Aspek | K-Means | Bisecting K-Means | Agglomerative |
|-------|---------|-------------------|---------------|
| Pendekatan | Flat | Divisive (top-down) | Agglomerative (bottom-up) |
| Stabilitas | Rendah (sensitif init) | Sedang | Tinggi (deterministic) |
| Skalabilitas | Tinggi | Tinggi | Rendah |
| Hierarki | ❌ | Sebagian | ✅ Penuh (dendrogram) |
| Kecepatan | Paling cepat | Cepat | Lambat |

---

## Referensi

- **Implementasi**: [scikit-learn BisectingKMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.BisectingKMeans.html) (sklearn >= 1.1)
- **Paper**: Steinbach, M., Karypis, G., & Kumar, V. (2000). "A Comparison of Document Clustering Techniques." *KDD Workshop on Text Mining*.
