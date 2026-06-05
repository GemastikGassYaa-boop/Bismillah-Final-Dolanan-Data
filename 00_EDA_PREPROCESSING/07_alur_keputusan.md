# 07 — Alur Keputusan EDA → Preprocessing → Model

> **Cara pakai**: Ikuti pohon keputusan dari atas ke bawah. Tiap pertanyaan membawamu
> ke langkah preprocessing yang tepat, dan akhirnya ke pilihan model yang paling cocok.

---

## MASTER DECISION TREE

```
DATA BARU DITERIMA
│
├── [LANGKAH 1] PAHAMI DATA DULU
│   ├── df.shape → berapa baris/kolom?
│   ├── df.dtypes → tipe data sudah benar?
│   ├── df.head() → lihat sekilas
│   └── df.describe() → statistik dasar
│
├── [LANGKAH 2] CEK MISSING VALUE
│   ├── df.isnull().sum()
│   │
│   ├── Ada missing?
│   │   ├── TIDAK → lanjut ke langkah 3
│   │   └── YA →
│   │       ├── < 5%   → SimpleImputer(median) untuk numerik
│   │       ├── 5-20%  → KNNImputer(k=5)
│   │       ├── 20-50% → IterativeImputer + is_missing flag
│   │       └── > 50%  → Drop kolom (atau domain knowledge)
│
├── [LANGKAH 3] ANALISIS DISTRIBUSI
│   ├── df.hist() atau df.skew()
│   │
│   ├── Ada fitur dengan |skewness| > 1?
│   │   ├── YA → Log1p atau Box-Cox transform
│   │   └── TIDAK → lanjut
│   │
│   └── Ada distribusi bimodal? (2 puncak di histogram)
│       └── → Sinyal natural clusters, K-Means/GMM dengan k=2 bisa bagus!
│
├── [LANGKAH 4] ANALISIS OUTLIER
│   ├── Boxplot atau IQR method
│   │
│   └── Ada outlier signifikan?
│       ├── TIDAK → lanjut ke langkah 5
│       └── YA →
│           ├── Bermakna bisnis (VIP, fraud, kondisi kritis)?
│           │   └── → PERTAHANKAN → pilih DBSCAN/HDBSCAN/KMedoids
│           └── Noise (error input, sensor rusak)?
│               └── → HAPUS atau CAP ke batas IQR → K-Means aman
│
├── [LANGKAH 5] ANALISIS KORELASI
│   ├── df.corr() → heatmap
│   │
│   └── Ada pasangan fitur |r| > 0.85?
│       ├── YA →
│       │   ├── Pilih 1 dari pasangan (domain knowledge)
│       │   └── Atau PCA untuk reduksi dimensi
│       └── TIDAK → semua fitur bisa dipakai
│
├── [LANGKAH 6] CIRI DATA → PILIH MODEL
│   │
│   ├── Cluster berbentuk bola, tidak ada noise banyak, data normal?
│   │   └── → K-Means (cepat, mudah diinterpretasi)
│   │
│   ├── Ada noise/outlier bermakna, bentuk cluster non-spherical?
│   │   └── → DBSCAN atau HDBSCAN
│   │
│   ├── Distribusi Gaussian, ada probabilistic membership?
│   │   └── → Gaussian Mixture Model (GMM)
│   │
│   ├── Ingin visualisasi hierarki, tidak tahu jumlah cluster?
│   │   └── → Agglomerative Clustering + dendrogram
│   │
│   ├── Outlier banyak, ingin centroid yang robust?
│   │   └── → K-Medoids
│   │
│   └── Data high-dimensional (> 20 fitur)?
│       └── → UMAP + Clustering atau PCA dulu
│
└── [LANGKAH 7] EVALUASI MULTI-METRIK
    ├── Silhouette Score (range -1 sampai 1, makin tinggi makin baik)
    ├── Davies-Bouldin Index (makin kecil makin baik)
    └── Calinski-Harabasz Score (makin tinggi makin baik)
```

---

## SKENARIO END-TO-END

### 🛒 Skenario 1: Data Retail/E-commerce

**Dataset**: CustomerID, Age, Gender, Annual_Income, Purchase_Frequency, Total_Spending, Last_Purchase_Days

**Alur:**
```
1. STATISTIK DESKRIPTIF:
   df.describe() →
   - Total_Spending: mean=800, median=250 (mean >> median = sangat right-skewed!)
   - Purchase_Frequency: max=50, tapi 75% percentile=5 (ada VIP buyer)
   - Last_Purchase_Days: normal, range 1-365

2. MISSING VALUE:
   - Gender missing 3% → mode imputation ('Female')
   - Annual_Income missing 8% → KNNImputer

3. DISTRIBUSI:
   - Total_Spending skewness = 3.2 → LOG TRANSFORM! (np.log1p)
   - Purchase_Frequency skewness = 2.8 → LOG TRANSFORM!
   - Age, Last_Purchase_Days → normal, OK

4. OUTLIER:
   - Total_Spending outlier (>3σ): top 5 pelanggan spending sangat tinggi
   → PERTAHANKAN! Ini VIP customers. Buat cluster tersendiri.

5. FEATURE ENGINEERING (RFM):
   df['R'] = df['Last_Purchase_Days']        # Recency
   df['F'] = np.log1p(df['Purchase_Frequency'])  # Frequency (log-transform)
   df['M'] = np.log1p(df['Total_Spending'])      # Monetary (log-transform)

6. PREPROCESSING:
   from sklearn.preprocessing import StandardScaler
   scaler = StandardScaler()
   X = scaler.fit_transform(df[['R', 'F', 'M', 'Age']])

7. MODEL: K-Means (k=4-5)
   - Gunakan Elbow method + Silhouette score untuk pilih k
   - 4 cluster tipikal RFM: Champions, Loyal, At-Risk, Lost

8. INTERPRETASI CLUSTER:
   df.groupby('cluster')[['R', 'F', 'M']].mean()
   → Label berdasarkan nilai rata-rata RFM
```

---

### 📡 Skenario 2: Data Sensor IoT (Predictive Maintenance)

**Dataset**: timestamp, machine_id, temperature, vibration, pressure, rpm, hours_running

**Alur:**
```
1. STATISTIK DESKRIPTIF:
   - temperature: mean=72, std=15, max=250 (ada spike!)
   - vibration: mean=0.3, ada nilai 15 (10x normal)
   - pressure: normal range

2. MISSING VALUE:
   - Beberapa reading null saat sensor offline
   → Forward-fill (kondisi sebelumnya = estimasi terbaik untuk sensor)
   df[sensor_cols] = df[sensor_cols].fillna(method='ffill')

3. DISTRIBUSI:
   - temperature bimodal! (ada 2 mode: idle ~60°C, running ~85°C)
   → SINYAL: ada 2 mode operasi natural → K-Means(k=2) atau GMM!

4. OUTLIER:
   - temperature=250 → di luar batas fisik mesin (max spec=120°C)
   → HAPUS/replace NaN, lalu forward-fill
   - vibration=15 saat temperature=95 → PERTAHANKAN! Ini anomali operasional

5. FEATURE ENGINEERING:
   df['temp_rolling_5'] = df.groupby('machine_id')['temperature'].transform(
       lambda x: x.rolling(5, min_periods=1).mean()
   )
   df['vib_rate_change'] = df['vibration'].diff().abs()

6. PREPROCESSING:
   MinMaxScaler (nilai sensor punya batas fisik wajar)

7. MODEL: DBSCAN
   - eps dan min_samples perlu di-tune
   - Cluster -1 = anomali operasional (maintenance needed!)
   - Cluster 0 = operasi normal
   - Cluster 1 = operasi beban berat

8. AKSI BISNIS:
   mesin[cluster == -1] → kirim alert maintenance
   mesin[cluster == 1] → monitor ketat, jadwalkan service
```

---

### 🏥 Skenario 3: Data Asuransi Kesehatan

**Dataset**: age, gender, bmi, smoker, region, children, charges (premi/klaim)

**Alur:**
```
1. STATISTIK DESKRIPTIF:
   - charges: mean=13270, median=9382 (mean >> median → right-skewed Pareto)
   - bmi: mendekati normal (mean=30.7, std=6.1)
   - smoker: 20% Yes, 80% No (imbalanced binary)

2. MISSING VALUE:
   - Tidak ada missing (data bersih)

3. DISTRIBUSI:
   - charges histogram: bimodal! (cluster non-smoker murah, smoker mahal)
   → SINYAL KUAT: ada segmen biaya tinggi vs biaya rendah
   - bmi: normal, tapi ada sedikit outlier (bmi=53)

4. OUTLIER:
   - charges > 50000: beberapa kasus (0.5%)
   → PERTAHANKAN! Ini klaim besar, mungkin penyakit kronis serius
   - bmi = 53: tinggi tapi mungkin nyata (obesitas ekstrem)
   → PERTAHANKAN dengan catatan

5. FEATURE ENGINEERING:
   # Fitur interaksi: apakah BMI + smoker punya efek kombinasi?
   df['bmi_smoker'] = df['bmi'] * (df['smoker'] == 'Yes').astype(int)
   # Log transform klaim
   df['log_charges'] = np.log1p(df['charges'])
   # Kategori BMI
   df['bmi_category'] = pd.cut(df['bmi'], bins=[0,18.5,25,30,100], 
                                labels=['Underweight','Normal','Overweight','Obese'])

6. PREPROCESSING:
   # Encoding kategorikal
   df = pd.get_dummies(df, columns=['gender', 'region', 'bmi_category'])
   # Scale numerik
   StandardScaler untuk: age, bmi, log_charges
   
7. MODEL: GMM (n_components=3-4)
   - Cocok karena charges distribusi mixed (Gaussian campuran)
   - Atau K-Means setelah log-transform

8. INTERPRETASI:
   Cluster 0: Muda, sehat, bukan perokok → "Low Risk"
   Cluster 1: Menengah, BMI normal, bukan perokok → "Medium Risk"  
   Cluster 2: Perokok atau BMI tinggi → "High Risk"
   Cluster 3: Tua + perokok + BMI tinggi → "Critical Risk"
   → Aksi: tarif premi berbeda per segmen
```

---

### 💰 Skenario 4: Data Keuangan (Credit Card Customers)

**Dataset**: balance, purchases, credit_limit, payments, minimum_payments, cash_advance

**Alur:**
```
1. STATISTIK DESKRIPTIF:
   - balance: sangat right-skewed (banyak yang saldo rendah, sedikit sangat tinggi)
   - credit_limit: right-skewed
   - minimum_payments: ada beberapa NaN (nasabah tidak pernah bayar minimum)

2. MISSING VALUE:
   - minimum_payments missing → bermakna! Mungkin = 0 (tidak pernah bayar)
   → isi dengan 0 berdasarkan domain knowledge
   - credit_limit missing → KNNImputer

3. DISTRIBUSI:
   - Hampir semua fitur right-skewed → LOG TRANSFORM SEMUA fitur monetary

4. OUTLIER:
   - balance > 99th percentile → PERTAHANKAN (nasabah dengan saldo besar)
   → Ini nasabah yang mungkin butuh produk premium

5. FEATURE ENGINEERING:
   # Rasio utilisasi kartu (penting!)
   df['utilization'] = df['balance'] / df['credit_limit']
   # Rasio pembayaran
   df['payment_ratio'] = df['payments'] / df['balance']
   # Cash advance ratio
   df['cash_advance_ratio'] = df['cash_advance'] / df['credit_limit']

6. PREPROCESSING:
   # Fitur setelah FE, log-transform yang skewed
   for col in monetary_cols:
       df[col] = np.log1p(df[col])
   StandardScaler untuk semua

7. MODEL: K-Means (k=4-6) atau Agglomerative
   - Gunakan Elbow + Silhouette
   - Agglomerative dengan Ward linkage bagus untuk data ini

8. INTERPRETASI CLUSTER:
   Cluster 0: Balance tinggi, payment rendah → "Revolvers" (berisiko default)
   Cluster 1: Balance rendah, payment rutin → "Transactors" (bayar lunas tiap bulan)
   Cluster 2: Cash advance tinggi → "Cash advancers" (butuh uang cash)
   Cluster 3: Credit limit rendah, balance rendah → "Low activity"
```

---

## Checklist Cepat untuk Live Coding (5 menit pertama)

```python
# === BLOK EDA CEPAT — COPY PASTE SAAT KOMPETISI ===

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

df = pd.read_csv('data.csv')

# 1. Basic info
print(df.shape)
print(df.dtypes)
print(df.describe())

# 2. Missing
print("\nMissing:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 3. Distribusi & skewness
print("\nSkewness:")
print(df.select_dtypes('number').skew().sort_values(ascending=False))

# 4. Outlier quick check
for col in df.select_dtypes('number').columns:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df[col] < q1-1.5*iqr) | (df[col] > q3+1.5*iqr)).sum()
    if n_out > 0:
        print(f"{col}: {n_out} outlier")

# 5. Korelasi tinggi
corr = df.select_dtypes('number').corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
high_corr = [(c, r, upper.loc[c, r]) for c in upper.columns 
             for r in upper.index if upper.loc[r, c] > 0.8]
print("\nKorelasi tinggi:", high_corr)
```
