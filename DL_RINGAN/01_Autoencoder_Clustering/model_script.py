"""
Autoencoder + K-Means Clustering
Dataset: Wholesale Customers (8 fitur, 440 baris)
Arsitektur: 3-layer encoder/decoder yang ringan dan cepat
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
    from tensorflow.keras import layers, Model
    from tensorflow.keras.callbacks import EarlyStopping
    print(f"TensorFlow {tf.__version__} tersedia")
    USE_TF = True
except ImportError:
    try:
        import keras
        from keras import layers, Model
        from keras.callbacks import EarlyStopping
        print("Keras standalone tersedia")
        USE_TF = True
    except ImportError:
        print("TensorFlow/Keras tidak tersedia — pakai PCA sebagai fallback")
        USE_TF = False

# ============================================================
# STEP 2: LOAD DATA
# ============================================================

df = pd.read_csv('dataset/data.csv')
print(f"\nShape: {df.shape}")
print(df.describe().round(0))

# Fitur numerik saja (drop Channel dan Region untuk clustering)
num_cols = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents', 'Delicassen']
print(f"\nFitur untuk clustering: {num_cols}")
print(f"Skewness: {df[num_cols].skew().round(2).to_dict()}")

# ============================================================
# STEP 3: PREPROCESSING
# Log-transform sangat penting untuk Wholesale (semua right-skewed!)
# MinMaxScaler untuk [0,1] — cocok untuk aktivasi sigmoid di decoder
# ============================================================

# Log-transform semua fitur (semua > 0)
df_log = df[num_cols].copy()
for col in num_cols:
    df_log[col] = np.log1p(df[col])

# MinMaxScaler: normalisasi ke [0, 1] — WAJIB untuk autoencoder
scaler = MinMaxScaler()
X = scaler.fit_transform(df_log).astype(np.float32)

n_features = X.shape[1]  # 6 fitur
print(f"\nSetelah preprocessing: X.shape = {X.shape}, range [{X.min():.2f}, {X.max():.2f}]")

# ============================================================
# STEP 4: BANGUN DAN LATIH AUTOENCODER
# ============================================================

if USE_TF:
    # --- Arsitektur Autoencoder Ringan ---
    # Encoder
    # Input → 32 neuron → 16 neuron → 6 neuron (latent)
    # Makin kecil latent dim = makin terpaksa mengkompresi = representasi lebih bermakna

    LATENT_DIM = 6   # ⭐ TUNING: 2-16, makin kecil makin kompres (tapi terlalu kecil = info hilang)

    # Bangun dengan functional API agar encoder bisa dipisah
    inputs = keras.Input(shape=(n_features,))   # input layer

    # --- Encoder layers ---
    # ⭐ TUNING arsitektur: coba [64,32] atau [32,16] tergantung data
    x = layers.Dense(32, activation='relu')(inputs)   # layer 1: 32 neuron, relu
    x = layers.Dense(16, activation='relu')(x)        # layer 2: 16 neuron, relu
    latent = layers.Dense(LATENT_DIM, activation='linear')(x)  # bottleneck: linear (biarkan free)

    # --- Decoder layers ---
    x = layers.Dense(16, activation='relu')(latent)   # mirror encoder
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(n_features, activation='sigmoid')(x)  # sigmoid karena input [0,1]

    # Model lengkap
    autoencoder = Model(inputs, outputs, name='autoencoder')

    # Model encoder saja (untuk ekstrak latent space)
    encoder = Model(inputs, latent, name='encoder')

    # Compile
    autoencoder.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),  # ⭐ TUNING: 0.0001 - 0.01
        loss='mse'  # Mean Squared Error untuk rekonstruksi
    )

    autoencoder.summary()

    # ============================================================
    # STEP 5: TRAINING
    # ============================================================

    early_stop = EarlyStopping(
        monitor='val_loss',   # pantau validation loss
        patience=10,          # ⭐ TUNING: berhenti jika tidak ada perbaikan 10 epoch
        restore_best_weights=True
    )

    history = autoencoder.fit(
        X, X,                  # input = output = X (rekonstruksi)
        epochs=100,            # ⭐ TUNING: 50-200 epoch
        batch_size=32,         # ⭐ TUNING: 16-64, kecil = lebih stabil
        validation_split=0.2,  # 20% untuk validation
        callbacks=[early_stop],
        verbose=0              # sembunyikan output training per epoch
    )

    print(f"\nTraining selesai di epoch {len(history.history['loss'])}")
    print(f"Training loss akhir : {history.history['loss'][-1]:.6f}")
    print(f"Validation loss akhir: {history.history['val_loss'][-1]:.6f}")

    # Plot training history
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history.history['loss'], label='Train Loss')
    ax.plot(history.history['val_loss'], label='Val Loss')
    ax.set_title('Training History Autoencoder')
    ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
    ax.legend()
    plt.tight_layout()
    plt.savefig('autoencoder_training.png', dpi=100, bbox_inches='tight')
    plt.show()

    # ============================================================
    # STEP 6: EKSTRAK LATENT SPACE
    # ============================================================

    X_latent = encoder.predict(X, verbose=0)  # encode semua data
    print(f"\nLatent space shape: {X_latent.shape}")

else:
    # Fallback: pakai PCA sebagai pengganti autoencoder
    print("\nFallback: menggunakan PCA sebagai pengganti Autoencoder")
    pca = PCA(n_components=6, random_state=42)
    X_latent = pca.fit_transform(X)
    print(f"PCA 6D shape: {X_latent.shape}")
    print(f"Explained variance: {pca.explained_variance_ratio_.sum()*100:.1f}%")

# ============================================================
# STEP 7: CLUSTERING DI LATENT SPACE
# ============================================================

# Cari k optimal di latent space
k_range = range(2, 9)
sil_scores = [silhouette_score(X_latent,
              KMeans(k, n_init=10, random_state=42).fit_predict(X_latent))
              for k in k_range]

k_opt = list(k_range)[sil_scores.index(max(sil_scores))]
print(f"\nk optimal di latent space: {k_opt}")

# Training K-Means di latent space
kmeans = KMeans(n_clusters=k_opt, n_init=20, random_state=42)
labels = kmeans.fit_predict(X_latent)
df['cluster'] = labels

# ============================================================
# STEP 8: EVALUASI
# ============================================================

sil = silhouette_score(X_latent, labels)
dbi = davies_bouldin_score(X_latent, labels)
chi = calinski_harabasz_score(X_latent, labels)

print(f"\n=== EVALUASI ===")
print(f"Silhouette Score     : {sil:.4f}")
print(f"Davies-Bouldin Index : {dbi:.4f}")
print(f"Calinski-Harabasz    : {chi:.4f}")

# ============================================================
# STEP 9: VISUALISASI LATENT SPACE
# ============================================================

# PCA 2D dari latent space untuk visualisasi
X_vis = PCA(n_components=2, random_state=42).fit_transform(X_latent)

fig, ax = plt.subplots(figsize=(8, 6))
warna = plt.cm.Set1(np.linspace(0, 0.9, k_opt))
for k in range(k_opt):
    mask = labels == k
    ax.scatter(X_vis[mask, 0], X_vis[mask, 1], c=[warna[k]], s=50, alpha=0.8, label=f'Cluster {k}')
ax.set_title(f'Autoencoder Latent Space (PCA 2D)\nk={k_opt}, Silhouette={sil:.4f}', fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('autoencoder_clusters.png', dpi=100, bbox_inches='tight')
plt.show()

# ============================================================
# STEP 10: PROFILING CLUSTER
# ============================================================

print(f"\n=== PROFIL CLUSTER (nilai asli, ribuan) ===")
print(df.groupby('cluster')[num_cols].mean().round(0))
