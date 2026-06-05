# HDBSCAN — Hierarchical DBSCAN

## Cara Kerja (Intuitif)

HDBSCAN adalah evolusi DBSCAN yang menyelesaikan kelemahan terbesar DBSCAN:
**tidak bisa menangani cluster dengan densitas berbeda-beda**.

DBSCAN menggunakan `eps` yang sama untuk semua cluster.
Jika cluster A sangat padat (jarak antar titik kecil) dan cluster B jarang (jarak besar),
satu nilai `eps` tidak bisa cocok untuk keduanya.

**HDBSCAN menyelesaikan ini dengan:**
1. **Hierarchy**: membangun hierarki cluster di berbagai level densitas
2. **Stability**: pilih cluster yang paling "stabil" lintas level densitas
3. **Automatic**: tidak butuh `eps` — hanya `min_cluster_size`!

**Proses (disederhanakan):**
1. Hitung *mutual reachability distance* antar semua pasangan titik
2. Bangun spanning tree minimum dari distance matrix
3. Ubah tree menjadi hierarki cluster (condensed tree)
4. Pilih cluster yang paling stabil dari hierarki tersebut
5. Titik yang tidak termasuk cluster stabil manapun → noise (-1)

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Handle density berbeda | Cluster padat dan jarang bisa terdeteksi sekaligus |
| ✅ Hanya 1 parameter kritis | `min_cluster_size` lebih intuitif dari `eps` DBSCAN |
| ✅ Tidak perlu k | Jumlah cluster otomatis |
| ✅ Soft clustering tersedia | `predict_proba` — mirip GMM tapi density-based |
| ✅ Lebih robust dari DBSCAN | Hasil lebih stabil terhadap variasi parameter |
| ❌ Lebih lambat dari DBSCAN | O(n log n) terbaik, bisa lebih lambat |
| ❌ Butuh library tambahan | `pip install hdbscan` (tidak di sklearn default) |
| ❌ Harder to interpret | Hierarki lebih kompleks dari dendrogram biasa |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | ✅ WAJIB | Berbasis jarak — wajib scale |
| **Handling outlier** | ❌ Tidak perlu | HDBSCAN tangani noise otomatis |
| **Handling missing** | ✅ WAJIB | Impute dulu |
| **Encoding kategorikal** | ✅ WAJIB | Numerik untuk jarak |
| **Reduksi dimensi** | Disarankan | UMAP sebelum HDBSCAN adalah kombinasi powerful |

---

## Hyperparameter Tuning

| Parameter | Default | Range Rekomendasi | Efek Dinaikkan | Efek Diturunkan | Metrik |
|-----------|---------|-------------------|----------------|-----------------|--------|
| `min_cluster_size` | 5 | 5 – 100 | Cluster lebih besar, lebih sedikit | Cluster kecil, lebih banyak noise | % noise, n_clusters |
| `min_samples` | None→=min_cluster_size | 1 – 50 | Lebih konservatif, lebih banyak noise | Lebih permisif | % noise |
| `cluster_selection_epsilon` | 0.0 | 0.0 – 1.0 | Cluster lebih besar (mirip DBSCAN) | Lebih banyak cluster kecil | Depends |
| `metric` | 'euclidean' | 'euclidean'/'manhattan' | – | – | Konteks |
| `cluster_selection_method` | 'eom' | 'eom'/'leaf' | 'eom'=cluster stabil; 'leaf'=cluster daun | – | – |

---

## HDBSCAN vs DBSCAN

| Aspek | DBSCAN | HDBSCAN |
|-------|--------|---------|
| Parameter utama | `eps` + `min_samples` | `min_cluster_size` |
| Density bervariasi | ❌ Tidak bisa | ✅ Bisa |
| Kecepatan | Lebih cepat | Lebih lambat |
| Tuning | Lebih sulit (eps) | Lebih intuitif |
| Soft clustering | ❌ | ✅ (opsional) |

---

## Karakteristik Data yang COCOK

- Data dengan cluster **density berbeda-beda**
- Anomaly detection dengan noise yang bervariasi
- Data biologis, teks (setelah embedding), geospasial
- Dataset medium-besar (ribuan hingga jutaan baris)

## Karakteristik Data yang TIDAK COCOK

- Dataset kecil (< 100 baris) — kurang stabil
- Ketika kecepatan sangat kritis (K-Means lebih cepat)
- Semua cluster harus penuh (tidak ada noise)

---

## Instalasi

```bash
pip install hdbscan
# atau: conda install -c conda-forge hdbscan
```

---

## Referensi

- **Paper**: Campello, R.J.G.B., Moulavi, D., & Sander, J. (2013). "Density-Based Clustering Based on Hierarchical Density Estimates." *PAKDD*, 160–172.
- **Dokumentasi**: [hdbscan.readthedocs.io](https://hdbscan.readthedocs.io)
- **GitHub**: [scikit-learn-contrib/hdbscan](https://github.com/scikit-learn-contrib/hdbscan)
