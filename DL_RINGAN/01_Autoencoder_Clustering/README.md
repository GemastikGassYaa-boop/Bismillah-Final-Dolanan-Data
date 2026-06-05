# Autoencoder + Clustering

## Cara Kerja (Intuitif)

Autoencoder adalah neural network yang belajar **merekonstruksi inputnya sendiri** melalui bottleneck.
Arsitektur terdiri dari:
- **Encoder**: kompres input ke dimensi lebih kecil (latent space)
- **Bottleneck (latent space)**: representasi compressed — ini yang dipakai untuk clustering!
- **Decoder**: rekonstruksi input dari latent space

```
Input (64D) → Encoder → Latent (8D) → Decoder → Rekonstruksi (64D)
                              ↑
                    Cluster di sini!
```

**Kenapa Autoencoder untuk Clustering?**
UMAP dan PCA adalah reduksi dimensi yang **fixed** — tidak bisa di-optimize untuk clustering.
Autoencoder bisa di-optimize untuk membuat latent space yang **bermakna untuk clustering**
(dengan menambahkan clustering loss ke training).

**Bedanya dengan UMAP:**
- UMAP: optimal untuk preservasi struktur, tapi training sekali
- Autoencoder: bisa di-fine-tune, bisa dikombinasi dengan clustering loss (Deep Embedded Clustering)

---

## Kelebihan & Kelemahan

| Aspek | Detail |
|-------|--------|
| ✅ Belajar representasi | Latent space optimal untuk data spesifik |
| ✅ Handle non-linearitas | Neural network bisa tangkap struktur sangat kompleks |
| ✅ Scalable | Bisa handle dataset besar dengan mini-batch |
| ✅ Denoising | Denoising autoencoder bisa handle noisy data |
| ❌ Butuh lebih banyak data | Neural network perlu lebih banyak data dari metode klasik |
| ❌ Lebih kompleks | Hyperparameter banyak (arsitektur, lr, epoch, dll.) |
| ❌ Training lebih lama | Dibanding K-Means yang detik |
| ❌ Butuh TensorFlow/PyTorch | Library tambahan |

---

## Preprocessing yang Dibutuhkan

| Aspek | Wajib? | Catatan |
|-------|--------|---------|
| **Scaling** | ✅ WAJIB (MinMaxScaler) | Input autoencoder biasanya [0,1] atau [-1,1] |
| **Handling missing** | ✅ WAJIB | Neural network tidak toleran NaN |
| **Encoding kategorikal** | ✅ WAJIB | One-hot encoding untuk kategorik |
| **Feature engineering** | Minimal | Autoencoder belajar sendiri, tapi input bermakna tetap membantu |

---

## Arsitektur Ringan (untuk Kompetisi)

```
Encoder: 
  Input → Dense(64, relu) → Dense(32, relu) → Latent(8)

Decoder:
  Latent(8) → Dense(32, relu) → Dense(64, relu) → Output (sigmoid)

Loss: Mean Squared Error (rekonstruksi)
Optimizer: Adam (lr=0.001)
Epochs: 50-100 (dengan early stopping)
Batch: 32-64
```

---

## Pipeline

```python
# 1. Train autoencoder
autoencoder.fit(X, X, epochs=50, ...)  # input = output = X

# 2. Ekstrak encoder
encoder = Model(autoencoder.input, bottleneck_layer.output)

# 3. Encode semua data
X_latent = encoder.predict(X)

# 4. Cluster di latent space
labels = KMeans(n_clusters=k).fit_predict(X_latent)
```

---

## Referensi

- **Deep Embedded Clustering (DEC)**: Xie, J., Girshick, R., & Farhadi, A. (2016). "Unsupervised Deep Embedding for Cluster Analysis." *ICML*.
- **Keras Autoencoder Guide**: [keras.io/examples/generative/vae](https://keras.io/examples/generative/vae)
- **GitHub**: [vlukiyanov/pt-dec](https://github.com/vlukiyanov/pt-dec)
