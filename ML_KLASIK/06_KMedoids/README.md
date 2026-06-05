# K-Medoids (PAM — Partitioning Around Medoids)

## Cara Kerja (Intuitif)

K-Medoids mirip K-Means, tapi dengan satu perbedaan fundamental:
- **K-Means**: centroid = **rata-rata** semua titik di cluster (bisa titik fiktif)
- **K-Medoids**: medoid = **titik data asli** yang paling representatif di cluster

**Kenapa ini penting?**
Bayangkan cluster berisi 5 customer dengan spending: 100, 120, 110, 900, 115.
- K-Means centroid: rata-rata = 269 (tidak ada yang benar-benar seperti ini)
- K-Medoids medoid: titik 110 atau 115 (ada orangnya yang representatif!)

**Proses PAM:**
1. Inisialisasi k titik sebagai medoid awal
2. Untuk setiap non-medoid, coba jadikan medoid — hitung total cost baru
3. Jika cost turun, lakukan swap (ganti medoid)
4. Ulangi sampai tidak ada swap yang mengurangi cost

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Robust terhadap outlier | Medoid = titik nyata, tidak tertarik oleh outlier seperti centroid K-Means |
| ✅ Interpretabel | Medoid adalah contoh nyata dari tiap cluster |
| ✅ Bisa pakai jarak apapun | Tidak terbatas Euclidean — bisa Manhattan, Cosine, Jaccard |
| ✅ Cocok data mixed/non-Euclidean | Karena medoid = titik asli |
| ❌ Lebih lambat dari K-Means | O(k × (n-k)²) per iterasi — lambat untuk data besar |
| ❌ Harus tentukan k | Sama seperti K-Means |
| ❌ Butuh library tambahan | `sklearn_extra` atau `kmedoids` (tidak di sklearn default) |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | Disarankan | Tidak se-wajib K-Means karena lebih robust, tapi tetap penting |
| **Handling outlier** | ❌ Tidak perlu | Kelebihan utama: robust terhadap outlier |
| **Handling missing** | ✅ WAJIB | Impute sebelum hitung jarak |
| **Encoding kategorikal** | Kondisional | Bisa pakai Gower distance untuk data mixed |
| **Reduksi dimensi** | Opsional | Untuk > 20 fitur |

---

## Hyperparameter Tuning

| Parameter | Default | Range Rekomendasi | Efek | Metrik |
|-----------|---------|-------------------|------|--------|
| `n_clusters` (k) | – | 2 – 15 | Sama dengan K-Means | Elbow (cost), Silhouette |
| `method` | 'pam' | 'pam'/'alternate'/'fastpam1' | 'pam' = akurat, 'fastpam1' = cepat | Cost, Silhouette |
| `metric` | 'euclidean' | 'euclidean'/'manhattan'/'cosine' | Sesuaikan konteks | – |
| `max_iter` | 100 | 100 – 300 | Lebih konvergen | – |
| `init` | 'heuristic' | 'heuristic'/'random'/'k-medoids++' | 'k-medoids++' biasanya lebih baik | Cost |

---

## K-Means vs K-Medoids

| Aspek | K-Means | K-Medoids |
|-------|---------|-----------|
| Representasi cluster | Rata-rata (fiktif) | Titik data nyata |
| Outlier | Sensitif | Robust |
| Kecepatan | Cepat | Lambat |
| Jenis jarak | Euclidean saja (praktis) | Apapun |
| Interpretasi | Perlu inverse_transform | Langsung — ada orangnya |

---

## Instalasi

```bash
pip install scikit-learn-extra
# atau: pip install kmedoids
```

---

## Karakteristik Data yang COCOK

- Dataset dengan **outlier bermakna** yang tidak ingin dihapus
- Data mixed (numerik + kategorikal) dengan Gower distance
- Ketika **medoid (contoh representatif)** lebih berguna dari rata-rata
- Dataset kecil-medium (< 10.000 baris karena kompleksitas)

## Karakteristik Data yang TIDAK COCOK

- Dataset besar → K-Means jauh lebih cepat
- Ketika centroid sudah cukup informatif → tidak perlu K-Medoids

---

## Referensi

- **Paper**: Kaufman, L., & Rousseeuw, P.J. (1987). "Clustering by Means of Medoids." *Statistical Data Analysis Based on the L1-Norm*.
- **Implementasi**: [scikit-learn-extra KMedoids](https://scikit-learn-extra.readthedocs.io/en/stable/generated/sklearn_extra.cluster.KMedoids.html)
- **GitHub**: [scikit-learn-contrib/scikit-learn-extra](https://github.com/scikit-learn-contrib/scikit-learn-extra)
