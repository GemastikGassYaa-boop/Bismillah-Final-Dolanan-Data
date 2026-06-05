# Gaussian Mixture Model (GMM)

## Cara Kerja (Intuitif)

GMM mengasumsikan data dihasilkan dari **campuran beberapa distribusi Gaussian**.
Tiap komponen Gaussian merepresentasikan satu cluster dengan pusat (mean) dan bentuk (covariance) sendiri.

**Perbedaan paling besar dari K-Means:**
- K-Means: setiap titik punya **1 label pasti** (hard assignment)
- GMM: setiap titik punya **probabilitas untuk setiap komponen** (soft assignment)
  Contoh: titik A → Cluster 0: 75%, Cluster 1: 20%, Cluster 2: 5%

**Algoritma EM (Expectation-Maximization):**
1. **E-step**: Hitung probabilitas tiap titik untuk tiap komponen
2. **M-step**: Update parameter Gaussian (mean, covariance, mixing weight) untuk maksimalkan likelihood
3. Ulangi hingga konvergen

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Soft assignment | Setiap titik punya probabilitas — informasi richer dari hard cluster |
| ✅ Cluster berbentuk elips | `covariance_type='full'` bisa tangkap cluster berbentuk apapun yang elipsoidal |
| ✅ Pemilihan model formal | BIC/AIC sebagai kriteria statistik untuk pilih n_components |
| ✅ Generative model | Bisa generate data baru yang mirip data asli |
| ❌ Sensitif inisialisasi | Bisa terjebak local optima — perbanyak `n_init` |
| ❌ Asumsi Gaussian | Jika distribusi sangat non-Gaussian, fit bisa buruk |
| ❌ Butuh data lebih banyak | `covariance_type='full'` butuh banyak titik per cluster |
| ❌ Tidak handle outlier | Tidak seperti DBSCAN, outlier tetap masuk salah satu cluster |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | ✅ WAJIB | GMM sensitif terhadap skala fitur |
| **Handling outlier** | Disarankan | Outlier bisa mendistorsi komponen Gaussian |
| **Handling missing** | ✅ WAJIB | Impute sebelum fit |
| **Encoding kategorikal** | ✅ WAJIB | GMM butuh numerik |
| **Log-transform skewed** | Disarankan | GMM mengasumsikan Gaussian — skewed data kurang cocok |

---

## Hyperparameter Tuning

| Parameter | Default | Range Rekomendasi | Efek Dinaikkan | Efek Diturunkan | Metrik |
|-----------|---------|-------------------|----------------|-----------------|--------|
| `n_components` | 1 | 2 – 15 | Lebih banyak cluster | Lebih sedikit | BIC, AIC, Silhouette |
| `covariance_type` | 'full' | 'full'/'tied'/'diag'/'spherical' | (lihat tabel di bawah) | – | Log-likelihood |
| `n_init` | 1 | 5 – 20 | Lebih stabil, lebih lambat | Mudah local optimum | Konsistensi |
| `max_iter` | 100 | 100 – 500 | Konvergen lebih baik | Bisa berhenti prematur | Convergence warning |
| `reg_covar` | 1e-6 | 1e-6 – 1e-3 | Lebih stabil numerik | Bisa singular matrix | – |

### Panduan `covariance_type`:

| Tipe | Bentuk Cluster | Parameter | Kapan Pakai |
|------|---------------|-----------|-------------|
| `'full'` | Elips bebas rotasi | Banyak | Dataset kecil-menengah, bentuk cluster bervariasi |
| `'tied'` | Elips sama semua cluster | Sedang | Cluster punya bentuk mirip |
| `'diag'` | Elips axis-aligned | Sedikit | Dataset besar |
| `'spherical'` | Bola (seperti K-Means) | Paling sedikit | Baseline, cluster bundar |

---

## Cara Memilih n_components

Gunakan **BIC (Bayesian Information Criterion)** atau **AIC (Akaike Information Criterion)**:
- Keduanya: **makin kecil makin baik**
- BIC lebih konservatif (cenderung pilih n lebih kecil)
- AIC lebih liberal (cenderung pilih n lebih besar)
- **Praktis**: pilih n di mana BIC minimal

---

## Karakteristik Data yang COCOK

- Distribusi data mendekati **campuran Gaussian** (cek QQ-plot)
- Cluster berbentuk **elips** (tidak harus bundar)
- Ingin mengetahui **probabilitas keanggotaan** (soft clustering)
- Data medis, sensor, profiling customer dengan overlap segmen
- Dataset medium (ratusan hingga puluhan ribu baris)

## Karakteristik Data yang TIDAK COCOK

- Cluster berbentuk sangat non-Gaussian (ring, spiral) → DBSCAN lebih baik
- Banyak outlier → akan "mencemari" komponen Gaussian
- Dataset sangat kecil (< 10× n_features per komponen)

---

## Referensi

- **Paper Klasik**: Dempster, A.P., Laird, N.M., & Rubin, D.B. (1977). "Maximum Likelihood from Incomplete Data via the EM Algorithm." *JRSS Series B*, 39(1), 1–38.
- **Implementasi**: [scikit-learn GaussianMixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html)
- **GitHub Referensi**: [ageron/handson-ml3](https://github.com/ageron/handson-ml3)
