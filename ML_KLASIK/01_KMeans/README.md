# K-Means Clustering

## Cara Kerja (Intuitif, Tanpa Rumus Berat)

Bayangkan kamu punya sekumpulan titik di kertas, dan kamu mau membagi mereka ke K grup.

1. **Inisialisasi**: Pilih K titik secara acak sebagai pusat cluster (centroid)
2. **Assignment**: Setiap titik data "bergabung" ke centroid terdekat (jarak Euclidean)
3. **Update**: Pindahkan centroid ke rata-rata titik yang bergabung di sana
4. **Ulangi** langkah 2-3 hingga centroid tidak bergerak lagi (konvergen)

`k-means++` inisialisasi memilih centroid awal yang tersebar jauh satu sama lain,
membuat konvergensi lebih stabil dan hasil lebih baik dari inisialisasi acak murni.

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Cepat dan efisien | O(nkdi) — cocok untuk data besar dan live coding |
| ✅ Mudah diinterpretasi | Centroid = "profil rata-rata" tiap cluster |
| ✅ Implementasi luas | Tersedia di semua library ML |
| ✅ Skalabel | Bisa pakai MiniBatch K-Means untuk data sangat besar |
| ❌ Harus tentukan k | Tidak otomatis, pakai Elbow + Silhouette |
| ❌ Sensitif outlier | Centroid tertarik ke outlier |
| ❌ Asumsi spherical | Cluster berbentuk bola, tidak bisa non-konveks |
| ❌ Sensitif skala | Wajib StandardScaler sebelum run |
| ❌ Tidak stabil | Hasil bisa berbeda tiap run (pakai random_state!) |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | ✅ WAJIB | StandardScaler atau MinMaxScaler. Tanpa ini, fitur berskala besar mendominasi jarak |
| **Handling outlier** | ✅ Disarankan | Cap atau remove. Outlier menarik centroid dan merusak cluster |
| **Handling missing** | ✅ WAJIB | K-Means tidak bisa handle NaN — impute dulu |
| **Encoding kategorikal** | ✅ WAJIB | One-hot encoding. K-Means butuh semua numerik |
| **Reduksi dimensi** | Opsional | PCA disarankan jika > 20 fitur (curse of dimensionality) |
| **Log-transform skewed** | Disarankan | Jika ada fitur skewness > 1, log1p sebelum scale |

---

## Hyperparameter Tuning

| Parameter | Default | Range Rekomendasi | Efek Dinaikkan | Efek Diturunkan | Metrik Evaluasi |
|-----------|---------|-------------------|----------------|-----------------|-----------------|
| `n_clusters` (k) | 8 | 2 – 15 | Cluster lebih kecil dan spesifik | Cluster lebih besar, kurang detail | Elbow plot, Silhouette |
| `n_init` | 10 | 10 – 50 | Lebih stabil, lebih lambat | Lebih cepat, bisa konvergen lokal | Inertia konsistensi |
| `max_iter` | 300 | 100 – 1000 | Lebih sering konvergen sempurna | Mungkin berhenti sebelum konvergen | Check convergence warning |
| `init` | 'k-means++' | 'k-means++' / 'random' | (k-means++ selalu lebih baik) | – | Inertia |
| `tol` | 1e-4 | 1e-4 – 1e-2 | Kriteria stop lebih ketat | Stop lebih cepat (kurang akurat) | – |

---

## Karakteristik Data yang COCOK

- Data numerik kontinu setelah di-scale
- Cluster diperkirakan **berbentuk bola** (spherical)
- Jumlah cluster diperkirakan seimbang (tidak terlalu imbalanced)
- Tidak ada banyak outlier ekstrem
- Dimensi tidak terlalu tinggi (< 20 fitur, atau PCA dulu)
- Data tabular dengan ukuran sedang (ratusan hingga ratusan ribu baris)

## Karakteristik Data yang TIDAK COCOK

- Cluster berbentuk bulan sabit, cincin, atau kurva (non-convex)
- Banyak outlier yang bermakna (gunakan DBSCAN)
- Jumlah cluster tidak diketahui dan sangat bervariasi
- Data kategorik dominan (K-Modes lebih cocok)
- Distribusi cluster sangat imbalanced (cluster kecil akan "dimakan" cluster besar)

---

## Cara Menentukan K

### Elbow Method
Plot inertia (sum of squared distances ke centroid) vs k.
Cari "siku" (elbow) — titik di mana penambahan k tidak lagi signifikan mengurangi inertia.

### Silhouette Score
Nilai -1 hingga 1. Makin tinggi makin baik. Pilih k yang memaksimalkan Silhouette.
`(b - a) / max(a, b)` di mana a = jarak ke cluster sendiri, b = jarak ke cluster terdekat lain.

### Kombinasi Keduanya
Pilih k di mana Silhouette tinggi DAN ada elbow di plot inertia.

---

## Referensi

- **Paper Original**: MacQueen, J. (1967). "Some methods for classification and analysis of multivariate observations." *Proceedings of the Fifth Berkeley Symposium*, 1, 281–297.
- **Implementasi**: [scikit-learn KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
- **GitHub Referensi**: [ageron/handson-ml3](https://github.com/ageron/handson-ml3) — Chapter 9: Unsupervised Learning
