# Variational Autoencoder (VAE) + Clustering

## Apa itu VAE?

VAE adalah **generative model** yang bukan sekedar encoder-decoder biasa.  
Perbedaan kunci dari Autoencoder biasa:

| | Autoencoder | VAE |
|---|---|---|
| Latent space | Vector deterministik | **Distribusi probabilistik** µ, σ |
| Encoding | z = encoder(x) | z ~ N(µ, σ²) |
| Output | Rekonstruksi saja | Rekonstruksi + bisa **generate** data baru |
| Loss | MSE rekonstruksi | MSE + KL Divergence |
| Clustering | Di latent vector | Di latent space (lebih smooth) |

```
Input x → Encoder → µ, log(σ²)
                         ↓ reparameterization trick
                     z = µ + ε*σ   ← ε ~ N(0,1)
                         ↓
                    Decoder → x̂ (rekonstruksi)
```

**Keunggulan VAE untuk Clustering**:
- Latent space lebih **smooth dan continuous** (ideal untuk clustering)
- Regularisasi KL Divergence mencegah latent space "berlubang"
- Bisa generate synthetic data untuk augmentasi

---

## Loss Function VAE

```
Loss_VAE = Reconstruction Loss + KL Divergence

Reconstruction Loss = MSE(x, x̂)   → ukur kualitas rekonstruksi
KL Divergence       = -½ Σ(1 + log(σ²) - µ² - σ²)   → paksa distribusi ≈ N(0,1)
```

**Reparameterization Trick**: `z = µ + ε*σ` (bukan langsung sample dari distribusi)
- Ini yang membuat gradient bisa mengalir melalui sampling!

---

## Arsitektur Ringan

```
Encoder:
  Input(5) → Dense(32, ReLU) → Dense(16, ReLU) → µ(4), log_var(4)
                                                         ↓
                                               z = µ + ε*exp(log_var/2)
Decoder:
  z(4) → Dense(16, ReLU) → Dense(32, ReLU) → Output(5, Sigmoid)

Loss: MSE + β * KL_Divergence
β (beta): hyperparameter bobot KL term (default=1, tuning 0.1-5)
```

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Smooth latent space | Regularisasi KL → lebih baik untuk clustering |
| ✅ Generative | Bisa generate data baru dari latent space |
| ✅ Probabilistic | Representasi uncertainty |
| ❌ Lebih kompleks dari AE | Implementasi reparameterization trick |
| ❌ Loss balance tricky | β terlalu besar → rekonstruksi buruk; terlalu kecil → KL tidak efektif |
| ❌ Butuh TF/Keras | Tapi ada fallback PCA |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | ✅ WAJIB (MinMaxScaler) | Input [0,1] untuk aktivasi sigmoid |
| **Encoding kategorikal** | ✅ Jika ada | One-hot atau ordinal untuk kategorik |
| **Handling missing** | ✅ WAJIB | NaN rusak training |

---

## Pipeline

```python
# 1. Bangun VAE (encoder + decoder + reparameterization)
vae, encoder = build_vae(n_features, latent_dim=4, beta=1.0)

# 2. Train
vae.fit(X, X, epochs=100, ...)

# 3. Ekstrak µ (bukan z!) untuk clustering
mu, log_var = encoder.predict(X)
# Gunakan µ, bukan z — µ lebih deterministik, lebih stabil untuk clustering

# 4. Cluster di µ space
labels = KMeans(k).fit_predict(mu)
```

---

## Referensi

- **VAE Original**: Kingma, D.P. & Welling, M. (2013). "Auto-Encoding Variational Bayes." *ICLR 2014*.
- **β-VAE**: Higgins et al. (2017). "β-VAE: Learning Basic Visual Concepts with a Constrained VAE." *ICLR 2017*.
- **VaDE**: Jiang et al. (2017). "Variational Deep Embedding: An Unsupervised and Generative Approach to Clustering." *IJCAI*.
