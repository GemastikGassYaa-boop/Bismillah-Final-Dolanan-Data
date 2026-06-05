# Agglomerative Hierarchical Clustering

## Cara Kerja (Intuitif)

Agglomerative ("bottom-up") memulai dengan **setiap titik sebagai cluster sendiri**,
lalu secara iteratif **menggabungkan 2 cluster terdekat** hingga tersisa k cluster.

**Analogi**: Bayangkan kamu punya 200 teman yang berdiri di lapangan.
1. Cari 2 orang yang paling dekat → mereka jadi 1 grup
2. Cari lagi 2 entitas (orang atau grup) yang paling dekat → gabung
3. Ulangi sampai tersisa k grup

**Hasil**: Dendrogram — pohon hierarki yang menunjukkan urutan penggabungan.
Dendrogram adalah **informasi unik** yang tidak ada di K-Means atau DBSCAN!

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Dendrogram | Visualisasi hierarki cluster — insight tambahan tentang struktur data |
| ✅ Tidak perlu tentukan k di awal | Bisa "potong" dendrogram di ketinggian berbeda untuk k berbeda |
| ✅ Deterministic | Hasil selalu sama (tidak bergantung random initialization) |
| ✅ Berbagai linkage criteria | Ward, complete, average, single — fleksibel |
| ❌ Kompleksitas O(n²) | Lambat untuk dataset besar (> 10.000 baris) |
| ❌ Tidak bisa undo | Penggabungan tidak bisa dibatalkan (greedy) |
| ❌ Sensitif outlier | Terutama dengan linkage='single' |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | ✅ WAJIB | Jarak antar cluster bergantung pada skala fitur |
| **Handling outlier** | Disarankan | Terutama untuk linkage='ward' atau 'complete' |
| **Handling missing** | ✅ WAJIB | Impute sebelum fit |
| **Encoding kategorikal** | ✅ WAJIB | Numerik untuk jarak |
| **Reduksi dimensi** | Opsional | PCA sebelum agglomerative mempercepat dan menstabilkan |

---

## Hyperparameter Tuning

| Parameter | Default | Range Rekomendasi | Efek | Metrik |
|-----------|---------|-------------------|------|--------|
| `n_clusters` | 2 | 2 – 15 | Jumlah cluster akhir | Silhouette, dendrogram |
| `linkage` | 'ward' | 'ward'/'complete'/'average'/'single' | Cara ukur jarak antar cluster | Silhouette per metode |
| `metric` | 'euclidean' | 'euclidean'/'manhattan'/'cosine' | Jarak antar titik | Konteks data |

### Panduan `linkage`:

| Linkage | Jarak dihitung dari | Karakteristik | Kapan Pakai |
|---------|---------------------|---------------|-------------|
| `'ward'` | Minimasi total within-SS | Cluster seimbang, compact | **Default terbaik** |
| `'complete'` | 2 titik terjauh antar cluster | Cluster compact, uniform | Jika ward gagal |
| `'average'` | Rata-rata semua pasangan | Antara complete dan single | Data tidak seimbang |
| `'single'` | 2 titik terdekat antar cluster | Rentan chain effect | Hindari untuk segmentasi |

---

## Membaca Dendrogram

```
         ┌─────────────────┐
         │                 │
    ┌────┘            ┌────┘
    │                 │
 ┌──┘ ┌──┐         ┌──┘
 A   B   C         D  E

- Tinggi garis = jarak saat penggabungan (makin tinggi = makin jauh/berbeda)
- "Potong" di ketinggian 2.5 → 3 cluster
- "Potong" di ketinggian 4.0 → 2 cluster
- Cluster yang bergabung di tinggi rendah = mirip satu sama lain
```

---

## Karakteristik Data yang COCOK

- Data medium (hingga ~10.000 baris)
- Ingin melihat **hierarki** antar cluster
- Tidak yakin berapa jumlah cluster yang tepat
- Data dengan struktur hierarkis alami (taksonomi, organisasi)

## Karakteristik Data yang TIDAK COCOK

- Dataset besar (> 10.000 baris) — gunakan K-Means atau HDBSCAN
- Ingin hasil yang cepat untuk iterasi — Agglomerative lambat
- Butuh centroid untuk interpretasi mudah — tidak ada centroid

---

## Referensi

- **Paper**: Ward, J.H. (1963). "Hierarchical grouping to optimize an objective function." *JASA*, 58(301), 236–244.
- **Implementasi**: [scikit-learn AgglomerativeClustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html)
