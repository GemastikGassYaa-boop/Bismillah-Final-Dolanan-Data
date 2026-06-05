"""
Variational Autoencoder (VAE) + K-Means Clustering
Dataset: Mall Customers (200 baris, fitur: Income, SpendingScore, Age)
Key concept: Latent space probabilistik → lebih smooth → lebih baik untuk clustering
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import warnings
warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')
np.random.seed(42)

# ============================================================
# STEP 1: COBA IMPORT TENSORFLOW/KERAS
# ============================================================

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.callbacks import EarlyStopping
    print(f"TensorFlow {tf.__version__} tersedia ✅")
    USE_TF = True
except ImportError:
    try:
        import keras
        from keras import layers
        from keras.callbacks import EarlyStopping
        print("Keras standalone tersedia ✅")
        USE_TF = True
    except ImportError:
        print("TensorFlow/Keras tidak tersedia — pakai PCA sebagai fallback ⚠️")
        USE_TF = False

# ============================================================
# STEP 2: LOAD DATA
# ============================================================

df = pd.read_csv('dataset/data.csv')
print(f"\nShape: {df.shape}")
print(df.head())

# Fitur untuk clustering: Income, SpendingScore, Age
# CustomerID dan Genre di-drop (ID bukan fitur bermakna, Genre dikodekan)
df['Genre_enc'] = (df['Genre'] == 'Male').astype(float)  # encode: Male=1, Female=0
fitur_cols = ['Annual_Income_k', 'Spending_Score', 'Age', 'Genre_enc']

print(f"\nFitur: {fitur_cols}")
print(df[fitur_cols].describe().round(2))

# ============================================================
# STEP 3: PREPROCESSING
# ============================================================

# MinMaxScaler [0,1] — WAJIB untuk aktivasi sigmoid di decoder VAE
scaler = MinMaxScaler()
X = scaler.fit_transform(df[fitur_cols]).astype(np.float32)

n_features = X.shape[1]
print(f"\nSetelah MinMaxScaler: X.shape = {X.shape}, range [{X.min():.2f}, {X.max():.2f}]")

# ============================================================
# STEP 4: BANGUN VAE (Variational Autoencoder)
# ============================================================

if USE_TF:

    LATENT_DIM = 4   # ⭐ TUNING: 2-8, lebih kecil = lebih terpaksa compress
    BETA = 1.0       # ⭐ TUNING: bobot KL Divergence (0.1=fokus rekonstruksi, 5=fokus smooth latent)

    # ============================================================
    # Sampling Layer — ini inti dari VAE!
    # Reparameterization Trick: z = mu + epsilon * sigma
    # Kenapa? Agar gradient bisa mengalir melalui operasi sampling
    # ============================================================
    class Sampling(layers.Layer):
        """
        Sampling z dari distribusi N(mu, sigma²).
        Reparameterization trick: z = mu + epsilon * exp(log_var/2)
        epsilon ~ N(0, I) — random, tapi gradient tetap bisa mengalir ke mu & log_var
        """
        def call(self, inputs):
            mu, log_var = inputs
            batch = tf.shape(mu)[0] if USE_TF else keras.backend.shape(mu)[0]
            dim = tf.shape(mu)[1] if USE_TF else keras.backend.shape(mu)[1]
            # Sample epsilon dari distribusi normal standar
            epsilon = tf.random.normal(shape=(batch, dim)) if USE_TF else \
                      keras.backend.random_normal(shape=(batch, dim))
            # z = mu + sigma * epsilon
            return mu + tf.exp(0.5 * log_var) * epsilon

    # --- Encoder ---
    encoder_inputs = keras.Input(shape=(n_features,), name='encoder_input')
    x = layers.Dense(32, activation='relu')(encoder_inputs)
    x = layers.Dense(16, activation='relu')(x)
    mu = layers.Dense(LATENT_DIM, name='mu')(x)           # mean
    log_var = layers.Dense(LATENT_DIM, name='log_var')(x) # log variance
    z = Sampling(name='sampling')([mu, log_var])           # sample z

    # Model encoder: input → (mu, log_var, z)
    encoder = keras.Model(encoder_inputs, [mu, log_var, z], name='encoder')

    # --- Decoder ---
    decoder_inputs = keras.Input(shape=(LATENT_DIM,), name='decoder_input')
    x = layers.Dense(16, activation='relu')(decoder_inputs)
    x = layers.Dense(32, activation='relu')(x)
    decoder_outputs = layers.Dense(n_features, activation='sigmoid')(x)

    decoder = keras.Model(decoder_inputs, decoder_outputs, name='decoder')

    # --- Model VAE lengkap ---
    class VAE(keras.Model):
        """VAE model lengkap dengan custom training step untuk loss = MSE + KL."""

        def __init__(self, encoder, decoder, beta=1.0):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder
            self.beta = beta

        def train_step(self, data):
            x = data[0] if isinstance(data, tuple) else data

            with tf.GradientTape() as tape:
                mu, log_var, z = self.encoder(x)
                x_recon = self.decoder(z)

                # Reconstruction loss: MSE per sampel → rata-rata
                recon_loss = tf.reduce_mean(tf.square(x - x_recon)) * n_features

                # KL Divergence: ukur seberapa jauh distribusi z dari N(0,1)
                # Formula: -½ * Σ(1 + log_var - mu² - exp(log_var))
                kl_loss = -0.5 * tf.reduce_mean(
                    tf.reduce_sum(1 + log_var - tf.square(mu) - tf.exp(log_var), axis=1)
                )

                total_loss = recon_loss + self.beta * kl_loss

            grads = tape.gradient(total_loss, self.trainable_variables)
            self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

            return {'loss': total_loss, 'recon_loss': recon_loss, 'kl_loss': kl_loss}

        def test_step(self, data):
            x = data[0] if isinstance(data, tuple) else data
            mu, log_var, z = self.encoder(x)
            x_recon = self.decoder(z)
            recon_loss = tf.reduce_mean(tf.square(x - x_recon)) * n_features
            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(1 + log_var - tf.square(mu) - tf.exp(log_var), axis=1)
            )
            total_loss = recon_loss + self.beta * kl_loss
            return {'loss': total_loss, 'recon_loss': recon_loss, 'kl_loss': kl_loss}

    vae = VAE(encoder, decoder, beta=BETA)
    vae.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001))

    encoder.summary()
    decoder.summary()

# ============================================================
# STEP 5: TRAINING
# ============================================================

if USE_TF:
    history = vae.fit(
        X,
        epochs=150,           # ⭐ TUNING: 100-300
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )

    train_losses = history.history['loss']
    val_losses = history.history.get('val_loss', [])

    print(f"\nTraining selesai di {len(train_losses)} epoch")
    print(f"Train loss akhir : {train_losses[-1]:.4f}")
    if val_losses:
        print(f"Val loss akhir   : {val_losses[-1]:.4f}")

    # Plot training history
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(train_losses, label='Train Loss')
    if val_losses:
        axes[0].plot(val_losses, label='Val Loss', linestyle='--')
    axes[0].set_title('Total VAE Loss (Recon + β*KL)', fontweight='bold')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].legend()

    if 'recon_loss' in history.history and 'kl_loss' in history.history:
        axes[1].plot(history.history['recon_loss'], label='Reconstruction Loss')
        axes[1].plot(history.history['kl_loss'], label='KL Divergence Loss')
        axes[1].set_title('Decomposisi Loss VAE', fontweight='bold')
        axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
        axes[1].legend()

    plt.tight_layout()
    plt.savefig('vae_training.png', dpi=100, bbox_inches='tight')
    plt.show()

# ============================================================
# STEP 6: EKSTRAK LATENT SPACE (Gunakan µ, bukan z!)
# ============================================================

if USE_TF:
    # ⭐ Penting: gunakan mu (mean), bukan z (sample)!
    # z memiliki noise epsilon → tidak stabil untuk clustering
    # mu adalah estimasi "lokasi" deterministik → lebih cocok untuk clustering
    mu_pred, log_var_pred, z_pred = encoder.predict(X, verbose=0)
    X_latent = mu_pred  # pakai mu untuk clustering
    print(f"\nLatent space (mu) shape: {X_latent.shape}")
    print(f"mu stats: mean={X_latent.mean():.3f}, std={X_latent.std():.3f}")

else:
    # Fallback: PCA sebagai pengganti VAE
    print("\nFallback: menggunakan PCA sebagai pengganti VAE")
    pca_fallback = PCA(n_components=4, random_state=42)
    X_latent = pca_fallback.fit_transform(X)
    print(f"PCA latent shape: {X_latent.shape}")
    print(f"Explained variance: {pca_fallback.explained_variance_ratio_.sum()*100:.1f}%")

# ============================================================
# STEP 7: CLUSTERING DI LATENT SPACE
# ============================================================

k_range = range(2, 9)
sil_scores = [silhouette_score(X_latent,
              KMeans(k, n_init=10, random_state=42).fit_predict(X_latent))
              for k in k_range]

k_opt = list(k_range)[sil_scores.index(max(sil_scores))]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(list(k_range), sil_scores, 'bo-', linewidth=2, markersize=8)
ax.axvline(x=k_opt, color='red', linestyle=':', label=f'k={k_opt} optimal')
ax.set_title('Silhouette Score di VAE Latent Space', fontweight='bold')
ax.set_xlabel('k'); ax.set_ylabel('Silhouette Score')
ax.legend()
plt.tight_layout()
plt.savefig('vae_silhouette.png', dpi=100, bbox_inches='tight')
plt.show()

print(f"\nk optimal: {k_opt}")

# Final clustering
kmeans = KMeans(n_clusters=k_opt, n_init=20, random_state=42)
labels = kmeans.fit_predict(X_latent)
df['cluster'] = labels

# ============================================================
# STEP 8: EVALUASI
# ============================================================

sil = silhouette_score(X_latent, labels)
dbi = davies_bouldin_score(X_latent, labels)
chi = calinski_harabasz_score(X_latent, labels)

# Bandingkan dengan Autoencoder biasa (PCA sebagai proxy) dan K-Means raw
sil_raw = silhouette_score(X, KMeans(k_opt, n_init=20, random_state=42).fit_predict(X))

print(f"\n{'Metrik':<25} {'VAE Latent':>12} {'Raw Data':>10}")
print("-" * 50)
print(f"{'Silhouette Score':<25} {sil:>12.4f} {sil_raw:>10.4f}")
print(f"{'Davies-Bouldin':<25} {dbi:>12.4f}")
print(f"{'Calinski-Harabasz':<25} {chi:>12.4f}")

# ============================================================
# STEP 9: VISUALISASI LATENT SPACE
# ============================================================

# Untuk visualisasi, pakai PCA 2D dari latent space
X_vis = PCA(n_components=2, random_state=42).fit_transform(X_latent)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
warna = plt.cm.Set1(np.linspace(0, 0.9, k_opt))

# Latent space
for k in range(k_opt):
    mask = labels == k
    axes[0].scatter(X_vis[mask, 0], X_vis[mask, 1],
                    c=[warna[k]], s=60, alpha=0.8, label=f'C{k}')
axes[0].set_title(f'VAE Latent Space (PCA 2D)\nk={k_opt}, Sil={sil:.4f}', fontweight='bold')
axes[0].legend()

# Raw data space
X_raw_vis = PCA(n_components=2, random_state=42).fit_transform(X)
labels_raw = KMeans(k_opt, n_init=20, random_state=42).fit_predict(X)
for k in range(k_opt):
    mask = labels_raw == k
    axes[1].scatter(X_raw_vis[mask, 0], X_raw_vis[mask, 1],
                    c=[warna[k]], s=60, alpha=0.8, label=f'C{k}')
axes[1].set_title(f'Raw Data (PCA 2D)\nk={k_opt}, Sil={sil_raw:.4f}', fontweight='bold')
axes[1].legend()

plt.suptitle('VAE Latent Space vs Raw Data — Mall Customers', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('vae_clusters.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 10: PROFILING CLUSTER
# ============================================================

print(f"\n=== PROFIL CLUSTER (nilai asli) ===")
profil_cols = ['Annual_Income_k', 'Spending_Score', 'Age']
print(df.groupby('cluster')[profil_cols].mean().round(1))

# Label cluster dengan interpretasi bisnis
print(f"\nDistribusi cluster:")
print(df['cluster'].value_counts().sort_index())
