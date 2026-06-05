# Jurnal & Referensi — Dolanan Data NEXUS 2026

Kumpulan referensi akademik, artikel, dan resource yang mendukung setiap metode clustering dalam proyek ini.

---

## 📚 Paper Utama Per Metode

### K-Means
- **MacQueen, J.** (1967). "Some methods for classification and analysis of multivariate observations." *Proceedings of the 5th Berkeley Symposium on Mathematical Statistics and Probability*, 1, 281–297.
- **Arthur, D. & Vassilvitskii, S.** (2007). "k-means++: The advantages of careful seeding." *SODA '07*. → Algoritma inisialisasi K-Means++ yang digunakan sklearn.
- **Rousseeuw, P.J.** (1987). "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis." *Journal of Computational and Applied Mathematics*, 20, 53–65. → Paper asli Silhouette Score.

### DBSCAN
- **Ester, M., Kriegel, H.-P., Sander, J., & Xu, X.** (1996). "A density-based algorithm for discovering clusters in large spatial databases with noise." *KDD-96*, 226–231. → Paper asli DBSCAN.

### Gaussian Mixture Model (GMM)
- **Dempster, A.P., Laird, N.M., & Rubin, D.B.** (1977). "Maximum likelihood from incomplete data via the EM algorithm." *Journal of the Royal Statistical Society B*, 39(1), 1–38. → Paper asli algoritma EM untuk GMM.
- **Schwarz, G.** (1978). "Estimating the dimension of a model." *Annals of Statistics*, 6(2), 461–464. → Paper asli BIC (Bayesian Information Criterion).

### Agglomerative Clustering
- **Ward, J.H.** (1963). "Hierarchical grouping to optimize an objective function." *Journal of the American Statistical Association*, 58(301), 236–244. → Linkage Ward yang paling umum digunakan.

### HDBSCAN
- **Campello, R.J.G.B., Moulavi, D., & Sander, J.** (2013). "Density-based clustering based on hierarchical density estimates." *PAKDD 2013*. → Paper asli HDBSCAN.
- **McInnes, L., Healy, J., & Astels, S.** (2017). "hdbscan: Hierarchical density based clustering." *The Journal of Open Source Software*, 2(11). → Python library HDBSCAN.

### K-Medoids
- **Kaufman, L. & Rousseeuw, P.J.** (1987). "Clustering by means of medoids." *Statistical Data Analysis Based on the L1 Norm and Related Methods*, 405–416. → Paper asli K-Medoids (PAM algorithm).

### UMAP
- **McInnes, L., Healy, J., & Melville, J.** (2018). "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction." *arXiv:1802.03426*. → Paper asli UMAP.

### Spectral Clustering
- **Ng, A.Y., Jordan, M.I., & Weiss, Y.** (2002). "On spectral clustering: Analysis and an algorithm." *NIPS 2001*, 849–856. → Paper klasik Spectral Clustering.
- **Von Luxburg, U.** (2007). "A tutorial on spectral clustering." *Statistics and Computing*, 17(4), 395–416. → Tutorial komprehensif.

### Bisecting K-Means
- **Steinbach, M., Karypis, G., & Kumar, V.** (2000). "A comparison of document clustering techniques." *KDD Workshop on Text Mining*. → Pengenalan Bisecting K-Means.

### Autoencoder Clustering
- **Xie, J., Girshick, R., & Farhadi, A.** (2016). "Unsupervised Deep Embedding for Cluster Analysis." *ICML 2016*. → Deep Embedded Clustering (DEC), basis untuk Autoencoder + Clustering.
- **Guo, X., Liu, X., Zhu, E., & Yin, J.** (2017). "Deep Clustering with Convolutional Autoencoders." *ICONIP 2017*.

### Self-Organizing Map (SOM)
- **Kohonen, T.** (1982). "Self-organized formation of topologically correct feature maps." *Biological Cybernetics*, 43(1), 59–69. → Paper asli SOM.
- **Kohonen, T.** (2001). *Self-Organizing Maps* (3rd ed.). Springer. → Buku lengkap SOM.

### Variational Autoencoder (VAE)
- **Kingma, D.P. & Welling, M.** (2013). "Auto-Encoding Variational Bayes." *ICLR 2014*. → Paper asli VAE.
- **Higgins, I., et al.** (2017). "β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework." *ICLR 2017*. → β-VAE untuk disentangled representation.
- **Jiang, Z., et al.** (2017). "Variational Deep Embedding: An Unsupervised and Generative Approach to Clustering." *IJCAI 2017*. → VaDE: VAE + GMM untuk clustering.

---

## 📊 Metrik Evaluasi Clustering

### Silhouette Score
- **Rousseeuw, P.J.** (1987). "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis." *Journal of Computational and Applied Mathematics*, 20, 53–65.
- Interpretasi: -1 (sangat buruk) ~ 0 (overlap) ~ 1 (sempurna). Nilai > 0.5 sudah cukup baik.

### Davies-Bouldin Index
- **Davies, D.L. & Bouldin, D.W.** (1979). "A cluster separation measure." *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 1(2), 224–227.
- Interpretasi: Semakin kecil semakin baik (0 = sempurna).

### Calinski-Harabasz Index
- **Caliński, T. & Harabasz, J.** (1974). "A dendrite method for cluster analysis." *Communications in Statistics*, 3(1), 1–27.
- Interpretasi: Semakin besar semakin baik (tidak ada batas atas).

### Adjusted Rand Index (ARI)
- **Hubert, L. & Arabie, P.** (1985). "Comparing partitions." *Journal of Classification*, 2(1), 193–218.
- Interpretasi: 0 = random, 1 = sempurna. Bisa negatif jika lebih buruk dari random.

---

## 🌐 Resource Online

### Tutorial & Guides
- [Scikit-learn Clustering Guide](https://scikit-learn.org/stable/modules/clustering.html) — dokumentasi resmi sklearn untuk semua metode
- [Towards Data Science: K-Means Clustering](https://towardsdatascience.com/k-means-clustering-algorithm-applications-evaluation-methods-and-drawbacks-aa03e644b48a)
- [Distill.pub: Understanding UMAP](https://pair-code.github.io/understanding-umap/) — visualisasi interaktif UMAP

### Keras/TF Resources
- [Keras VAE Example](https://keras.io/examples/generative/vae/) — contoh resmi VAE di keras.io
- [TF Autoencoder Tutorial](https://www.tensorflow.org/tutorials/generative/autoencoder)

### Libraries
| Library | Versi | Fungsi | Install |
|---------|-------|--------|---------|
| scikit-learn | ≥1.3 | K-Means, DBSCAN, GMM, Agglomerative, BisectingKMeans, HDBSCAN | `pip install scikit-learn` |
| hdbscan | ≥0.8 | HDBSCAN (lebih kaya fitur) | `pip install hdbscan` |
| sklearn_extra | ≥0.3 | K-Medoids | `pip install scikit-learn-extra` |
| umap-learn | ≥0.5 | UMAP | `pip install umap-learn` |
| minisom | ≥2.3 | SOM | `pip install minisom` |
| tensorflow | ≥2.10 | Autoencoder, VAE | `pip install tensorflow` |

---

## 📖 Buku Referensi

- **Aggarwal, C.C. & Reddy, C.K.** (2014). *Data Clustering: Algorithms and Applications*. CRC Press. → Buku komprehensif tentang semua metode clustering.
- **Bishop, C.M.** (2006). *Pattern Recognition and Machine Learning*. Springer. → Chapter 9 (Mixture Models & EM), Chapter 12 (PCA).
- **Goodfellow, I., Bengio, Y., & Courville, A.** (2016). *Deep Learning*. MIT Press. → Chapter 14 (Autoencoders). Tersedia gratis di [deeplearningbook.org](https://www.deeplearningbook.org/).

---

## 🏆 Kompetisi & Dataset

### Dataset Publik yang Sering Dipakai di Kompetisi Clustering
| Dataset | Baris | Fitur | Source |
|---------|-------|-------|--------|
| Mall Customers | 200 | 5 | Kaggle |
| Wholesale Customers | 440 | 8 | UCI ML Repository |
| Wine | 178 | 13 | UCI ML Repository |
| Iris | 150 | 4 | UCI ML Repository |
| Credit Card | ~9K | 18 | Kaggle |
| Online Retail | ~500K | 8 | UCI ML Repository |

### Tips Kompetisi Clustering
1. **EDA dulu**: distribusi, outlier, missing value sebelum preprocessing
2. **Log-transform** untuk right-skewed data sebelum clustering
3. **Coba multiple k**: jangan langsung percaya satu metrik
4. **Profiling cluster**: selalu beri nama bisnis yang masuk akal
5. **Visualisasi**: PCA 2D atau UMAP 2D untuk komunikasi ke juri
6. **Bandingkan minimal 2 metode**: tunjukkan yang terbaik + alasannya
