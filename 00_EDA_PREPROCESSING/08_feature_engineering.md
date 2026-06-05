# 08 — Feature Engineering untuk Clustering

> **Konsep penting**: Feature engineering untuk clustering **berbeda** dengan supervised learning.
> Di supervised learning, kamu membuat fitur untuk membantu model memprediksi target.
> Di clustering, kamu membuat fitur untuk **mengungkapkan struktur alami** yang tersembunyi.
> Tidak ada label yang bisa memvalidasi fiturmu — kamu harus mengandalkan domain knowledge.

---

## Prinsip Dasar Feature Engineering untuk Clustering

### 1. Fitur harus merepresentasikan MAKNA, bukan hanya angka
Alih-alih pakai `recency_days` dan `total_spending` langsung,
buat `RFM score` yang merangkum keduanya dalam konteks bisnis.

### 2. Dimensi terlalu banyak merusak clustering (Curse of Dimensionality)
Tambah fitur HANYA jika memberikan informasi yang belum ada.
Jika dua fitur sangat berkorelasi, pilih salah satu atau buat rasio.

### 3. Skala masih penting
Fitur baru yang kamu buat juga perlu di-scale. Jangan lupa!

### 4. ML Klasik butuh feature engineering lebih banyak dari DL
K-Means, DBSCAN, GMM bekerja di ruang fitur asli.
Autoencoder/VAE bisa belajar representasi sendiri, tapi tetap butuh input yang bermakna.

---

## Teknik-Teknik Feature Engineering

### 1. RFM Analysis (untuk Customer Data)

RFM adalah teknik segmentasi customer paling klasik dan terbukti:

```python
# ============================================================
# RFM Feature Engineering
# ============================================================
import pandas as pd
import numpy as np

# Asumsi: df berisi data transaksi per customer
# Kolom: customer_id, transaction_date, transaction_amount

tanggal_referensi = df['transaction_date'].max() + pd.Timedelta(days=1)

rfm = df.groupby('customer_id').agg(
    Recency   = ('transaction_date',   lambda x: (tanggal_referensi - x.max()).days),
    Frequency = ('transaction_id',     'count'),
    Monetary  = ('transaction_amount', 'sum')
).reset_index()

# Log-transform untuk mengurangi skewness RFM
# log1p = log(1+x), aman untuk nilai 0
rfm['R_log'] = np.log1p(rfm['Recency'])
rfm['F_log'] = np.log1p(rfm['Frequency'])
rfm['M_log'] = np.log1p(rfm['Monetary'])

# Interpretasi RFM:
# R rendah = baru beli = aktif = BAGUS
# F tinggi = sering beli = loyal = BAGUS
# M tinggi = banyak spend = valuable = BAGUS
```

---

### 2. Rasio (Ratio Features)

Rasio lebih bermakna daripada nilai absolut karena **menormalkan konteks**:

```python
# ============================================================
# Rasio: lebih informatif dari nilai absolut
# ============================================================

# Contoh: data keuangan kartu kredit
df['utilization_rate']    = df['balance'] / df['credit_limit']       # % kartu terpakai
df['payment_ratio']       = df['payments'] / (df['balance'] + 1)     # proporsi yang dibayar
df['cash_advance_ratio']  = df['cash_advance'] / df['credit_limit']  # intensitas tarik tunai

# Contoh: data HR
df['leave_usage_rate']    = df['leaves_taken'] / df['total_leaves']  # % cuti diambil
df['salary_growth_rate']  = (df['current_salary'] - df['starting_salary']) / df['starting_salary']

# Contoh: data retail
df['avg_order_value']     = df['total_spending'] / df['n_orders']    # rata-rata per transaksi
df['return_rate']         = df['items_returned'] / df['items_bought'] # tingkat pengembalian

# ⚠️ PERHATIAN: Selalu tambahkan +1 atau +epsilon di denominator untuk hindari division by zero
```

---

### 3. Agregasi (Aggregation Features)

Dari data granular, buat ringkasan per entitas:

```python
# ============================================================
# Agregasi: dari transaksi → profil customer
# ============================================================

# Dari data transaksi individual → profil per customer
customer_profile = df.groupby('customer_id').agg(
    n_transactions   = ('order_id',       'count'),
    total_spend      = ('amount',         'sum'),
    avg_spend        = ('amount',         'mean'),
    max_spend        = ('amount',         'max'),      # transaksi terbesar
    std_spend        = ('amount',         'std'),      # volatilitas pengeluaran
    n_categories     = ('category',       'nunique'),  # keragaman produk yang dibeli
    days_since_first = ('date', lambda x: (x.max() - x.min()).days)  # lama jadi customer
).reset_index()

# Fitur tambahan dari agregasi:
customer_profile['spend_consistency'] = (
    customer_profile['avg_spend'] / (customer_profile['std_spend'] + 1)
)  # tinggi = pengeluaran konsisten, rendah = tidak menentu

customer_profile['category_diversity'] = (
    customer_profile['n_categories'] / customer_profile['n_transactions']
)  # tinggi = beli banyak kategori per transaksi
```

---

### 4. Binning (Diskretisasi)

Mengubah numerik kontinu menjadi kategori, kadang lebih bermakna:

```python
# ============================================================
# Binning: mengkategorikan nilai kontinu
# ============================================================

# Equal-width binning (setiap bin ukuran sama)
df['age_group'] = pd.cut(
    df['age'],
    bins=[0, 25, 35, 50, 65, 100],
    labels=['Gen-Z', 'Millennial', 'Gen-X', 'Boomer', 'Senior']
)

# Equal-frequency binning / quantile binning (setiap bin jumlah data sama)
df['income_quartile'] = pd.qcut(
    df['annual_income'],
    q=4,                              # 4 kuantil = Q1, Q2, Q3, Q4
    labels=['Low', 'Medium', 'High', 'Very High']
)

# Custom binning berdasarkan domain knowledge BMI
df['bmi_category'] = pd.cut(
    df['bmi'],
    bins=[0, 18.5, 25.0, 30.0, float('inf')],
    labels=['Underweight', 'Normal', 'Overweight', 'Obese']
)

# Setelah binning, encode untuk clustering:
# One-hot encoding untuk K-Means
df_encoded = pd.get_dummies(df, columns=['age_group', 'income_quartile'])
# Atau ordinal encoding jika ada urutan makna
```

---

### 5. Cyclical Encoding (untuk Waktu/Musiman)

Data waktu yang dikodekan naif (bulan 1-12) akan punya masalah:
bulan 12 (Desember) dan bulan 1 (Januari) seharusnya DEKAT, tapi numeriknya jauh.
Solusi: encode sebagai sin dan cos.

```python
# ============================================================
# Cyclical Encoding: untuk data musiman/periodik
# ============================================================

# Contoh: bulan transaksi (1-12)
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)  # periodenya 12
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

# Contoh: jam dalam sehari (0-23)
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

# Contoh: hari dalam seminggu (0-6)
df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

# Kenapa pakai SIN + COS dua-duanya?
# → Karena sin saja tidak cukup: sin(0) = sin(180) = 0 (ambigu)
# → Kombinasi sin+cos memberikan titik unik di lingkaran unit
# Visualisasi: titik (sin, cos) membentuk lingkaran di 2D space
# Jarak Euclidean di 2D ini merepresentasikan kedekatan musiman dengan benar

# Hapus kolom asli setelah encoding (tidak perlu lagi)
df.drop(columns=['month', 'hour', 'day_of_week'], inplace=True, errors='ignore')
```

---

### 6. Interaction Features (Fitur Interaksi)

Dua fitur sendiri tidak bermakna, tapi kombinasinya bermakna:

```python
# ============================================================
# Interaction Features
# ============================================================

# Contoh asuransi: BMI + perokok (kombinasi risiko)
df['bmi_x_smoker'] = df['bmi'] * df['is_smoker']  # 0 jika non-smoker, BMI jika smoker

# Contoh retail: frekuensi × nilai rata-rata = total spend (tapi bisa lebih dari sekedar itu)
df['engagement_score'] = df['freq_visit'] * df['avg_session_duration']

# Contoh keuangan: leverage ratio
df['debt_to_income'] = df['total_debt'] / (df['annual_income'] + 1)

# Contoh HR: tahun kerja × performa
df['career_momentum'] = df['years_experience'] * df['performance_score']
```

---

### 7. Lag Features (untuk Time-Series atau Sequential Data)

Jika data punya urutan waktu:

```python
# ============================================================
# Lag Features: informasi dari periode sebelumnya
# ============================================================

# Contoh: data sensor — nilai 5 menit lalu
df['temp_lag_5'] = df['temperature'].shift(5)     # nilai 5 baris sebelumnya
df['temp_diff']  = df['temperature'].diff(1)       # perubahan dari baris sebelumnya

# Rolling statistics (window)
df['temp_ma_10']  = df['temperature'].rolling(window=10).mean()  # moving average 10
df['temp_std_10'] = df['temperature'].rolling(window=10).std()   # rolling std 10

# Jangan lupa: lag/rolling menghasilkan NaN di awal → perlu fillna atau dropna
df = df.dropna()  # atau df.fillna(method='bfill')
```

---

## Kapan Feature Engineering Manual Penting vs Minimal

| Situasi | Feature Engineering | Kenapa? |
|---------|---------------------|---------|
| K-Means, DBSCAN, GMM, Agglomerative | **SANGAT PENTING** | Algoritma bekerja di ruang fitur asli, tidak bisa belajar representasi |
| KMedoids | **PENTING** | Sama dengan K-Means, berbasis jarak di ruang fitur |
| HDBSCAN | **Moderat** | Lebih robust tapi tetap bergantung pada fitur bermakna |
| Autoencoder + Clustering | **Minimal** | Autoencoder belajar sendiri representasi terbaik dari data |
| VAE + Clustering | **Minimal** | Sama, bahkan lebih expressive dengan latent space |
| UMAP + Clustering | **Minimal** | UMAP preservasi struktur non-linear, fitur raw OK |

---

## Template Feature Engineering untuk Kompetisi

```python
# ============================================================
# TEMPLATE FEATURE ENGINEERING — COPY UNTUK KOMPETISI
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def feature_engineering(df):
    df = df.copy()
    
    # 1. Identifikasi tipe kolom
    num_cols = df.select_dtypes(include='number').columns.tolist()
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    
    # 2. Rasio fitur (jika ada pasangan yang bermakna)
    # Contoh: df['ratio_A_B'] = df['A'] / (df['B'] + 1)
    
    # 3. Log-transform fitur yang sangat skewed
    for col in num_cols:
        if abs(df[col].skew()) > 1 and df[col].min() >= 0:
            df[col + '_log'] = np.log1p(df[col])
    
    # 4. Encoding kategorikal
    for col in cat_cols:
        if df[col].nunique() <= 10:
            # One-hot untuk kategori sedikit
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            df = pd.concat([df, dummies], axis=1)
        else:
            # Frequency encoding untuk kategori banyak
            freq_map = df[col].value_counts(normalize=True)
            df[col + '_freq'] = df[col].map(freq_map)
    
    # 5. Drop kolom ID atau kolom asli yang sudah ada versi log/encoded
    # df.drop(columns=['id', 'original_skewed_col'], inplace=True)
    
    return df

# Scaling setelah feature engineering
def scale_features(X):
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler

X_engineered = feature_engineering(df)
X_scaled, scaler = scale_features(X_engineered.select_dtypes('number'))
```

---

## Checklist Feature Engineering Sebelum Clustering

- [ ] Apakah ada fitur RFM yang bisa dibuat dari data transaksi?
- [ ] Apakah ada rasio yang lebih bermakna dari nilai absolut?
- [ ] Apakah ada data waktu yang perlu cyclical encoding?
- [ ] Apakah ada fitur kategorikal yang perlu di-encode?
- [ ] Apakah ada fitur baru yang bisa dibuat dari kombinasi 2+ fitur?
- [ ] Setelah feature engineering, apakah ada fitur baru yang berkorelasi tinggi? (kalau ya, drop atau PCA)
- [ ] Sudah di-scale semua fitur numerik baru?
