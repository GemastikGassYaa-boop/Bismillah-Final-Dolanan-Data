# 06 — Panduan Konteks Data per Domain

> **Tujuan dokumen ini**: Di kompetisi, kamu akan diberi dataset dari domain tertentu.
> Sebelum memilih model, kamu HARUS tahu aturan main di domain itu.
> Tabel ini adalah "cheat sheet domain knowledge" yang menghemat waktu berpikir saat live coding.

---

## Prinsip Utama: KONTEKS BISNIS MENENTUKAN SEGALANYA

Keputusan teknis yang sama bisa **benar** di satu domain dan **salah** di domain lain:
- Menghapus outlier → **benar** untuk data sensor IoT (noise hardware)
- Menghapus outlier → **salah** untuk fraud detection (outlier = fraud!)
- Mengisi missing dengan median → **benar** untuk data survey umum
- Mengisi missing dengan 0 → **benar** untuk frekuensi kunjungan (tidak pernah = 0)

---

## Tabel Panduan per Domain

| Domain | Sikap Outlier | Sikap Distribusi Skewed | Sikap Missing Value | Alasan Bisnis |
|--------|--------------|------------------------|---------------------|---------------|
| Asuransi/Klaim | **PERTAHANKAN** — outlier = klaim besar, bisa fraud | Log-transform klaim (distribusi Pareto) | Cek apakah MNAR (orang kaya tidak mau lapor) | Klaim besar = kasus khusus yang justru menarik |
| Retail/Customer | **Pisahkan** — outlier bisa jadi segmen VIP tersendiri | Log/sqrt untuk transaksi | Median untuk penghasilan, 0 untuk frekuensi | Pelanggan VIP perlu treatment marketing berbeda |
| Sensor IoT | **HAPUS** — outlier hampir pasti noise sensor | Box-Cox jika perlu | Forward-fill (nilai sebelumnya) | Data fisik punya batas wajar, outlier = malfunction |
| Medis/Klinis | **INVESTIGASI DULU** — bisa kondisi langka | Pertahankan, jangan transform sembarangan | Iterative Imputer + flag | Nilai ekstrem mungkin = kondisi kritis yang bermakna |
| Keuangan/Bank | **PERTAHANKAN** — outlier = nasabah besar atau fraud | Log untuk saldo/transaksi | Tidak ada (data keuangan lengkap) atau mean | Nasabah high-value butuh produk berbeda |
| Marketing/CRM | **Pisahkan** — buat cluster "champion" tersendiri | Log untuk monetary value (RFM) | Modus untuk kategorikal, median numerik | Segmentasi untuk personalisasi campaign |
| HR/Sumber Daya | **INVESTIGASI** — outlier bisa top performer atau masalah | Relatif normal jika cleaned | Mean department untuk salary | Top performer bisa jadi benchmark, bukan dibuang |
| E-commerce | **PERTAHANKAN** — outlier = produk viral atau big buyer | Log untuk jumlah transaksi/pendapatan | 0 untuk item yang belum dibeli | Pembelian sedikit tapi mahal = segment premium |
| Healthcare Wearable | **HAPUS** jika noise, **PERTAHANKAN** jika anomali klinis | Bervariasi — cek per fitur | Forward-fill untuk data time-series | Detak jantung 300bpm = artefak, bukan kenyataan |
| Pendidikan | **PERTAHANKAN** — outlier = murid berbakat atau bermasalah | Relatif normal | Mean per kelas atau sekolah | Identifikasi murid butuh perhatian khusus |

---

## Detail Per Domain

### 🏥 Asuransi/Klaim

**Karakteristik data yang umum:**
- Klaim (`claim_amount`): distribusi Pareto/Exponential (banyak klaim kecil, sedikit klaim sangat besar)
- `age`, `premium`: relatif normal
- Banyak fitur binary (punya penyakit X atau tidak)

**Keputusan kritikal:**
```
outlier klaim besar?
├── Bisa = klaim legitimate besar (kecelakaan serius) → PERTAHANKAN
├── Bisa = fraud (klaim tidak wajar) → PERTAHANKAN untuk fraud detection cluster
└── JANGAN hapus kecuali jelas typo (klaim = $10 juta untuk obat flu)
```

**Preprocessing yang disarankan:**
- `claim_amount` → log1p transform (skewness Pareto)
- `policy_duration` → StandardScaler
- Missing `claim_amount` → mungkin MNAR (tidak pernah klaim = 0, bukan missing!) — **isi 0**
- Outlier: **Capping ringan** di 99.5 percentile saja, tidak hapus

**Model yang cocok:**
- DBSCAN/HDBSCAN (outlier = noise bisa dikeluarkan sebagai cluster -1)
- K-Means setelah log-transform (untuk segmentasi umum)
- GMM (komponen bisa merepresentasikan kelas risiko)

---

### 🛒 Retail/Customer (RFM Analysis)

**Karakteristik data yang umum:**
- `recency` (hari sejak terakhir beli): right-skewed
- `frequency` (jumlah transaksi): right-skewed, banyak customer 1 transaksi
- `monetary` (total pengeluaran): heavy right-tail (Pareto 80/20)

**Konsep RFM:**
```python
# RFM: 3 dimensi paling powerful untuk customer clustering
# R = Recency: berapa hari lalu terakhir beli? (kecil = lebih baik)
# F = Frequency: berapa kali beli dalam periode? (besar = lebih baik)
# M = Monetary: berapa total pengeluaran? (besar = lebih baik)

df['Recency']   = (tanggal_referensi - df['last_purchase_date']).dt.days
df['Frequency'] = df.groupby('customer_id')['order_id'].transform('count')
df['Monetary']  = df.groupby('customer_id')['order_value'].transform('sum')
```

**Keputusan kritikal:**
```
outlier monetary sangat besar?
├── Pelanggan VIP → PERTAHANKAN, buat segmen "Champions"
├── Transaksi error → HAPUS (cek dengan tim bisnis)
└── Tip: plot histogram monetary → jika bimodal, ada segmen jelas
```

**Preprocessing yang disarankan:**
- Log-transform R, F, M (semua right-skewed)
- StandardScaler setelah transform
- Missing frequency: **isi 0** (tidak pernah beli = 0)

**Label cluster yang bermakna (setelah K-Means k=4-5):**
| Cluster | R tinggi | F tinggi | M tinggi | Label |
|---------|----------|----------|----------|-------|
| A | R rendah | F tinggi | M tinggi | Champions (pelanggan terbaik) |
| B | R rendah | F sedang | M sedang | Loyal Customers |
| C | R tinggi | F rendah | M rendah | At-Risk (perlu reaktivasi) |
| D | R sangat tinggi | F sangat rendah | M sangat rendah | Lost Customers |

---

### 📡 Sensor IoT

**Karakteristik data yang umum:**
- Data time-series (tapi sering di-flatten per interval)
- Fitur: `temperature`, `vibration`, `pressure`, `rpm`, dll.
- Banyak missing karena sensor offline
- Outlier sering = malfunction sensor

**Keputusan kritikal:**
```
outlier nilai sensor?
├── Nilai fisik tidak mungkin (suhu -50°C atau 500°C)
│   └── → HAPUS / replace dengan NaN, lalu forward-fill
├── Nilai spike sesaat (outlier temporal)
│   └── → Rolling median smoothing
└── Nilai tinggi konsisten (alat memanas)
    └── → PERTAHANKAN! Ini anomali yang bermakna
```

**Preprocessing yang disarankan:**
- Forward-fill untuk missing (kondisi sebelumnya = estimasi terbaik)
- Winsorize / cap pada batas fisik yang diketahui
- Normalisasi MinMaxScaler (nilai sensor punya batas fisik)
- Feature engineering: `rolling_mean_5min`, `rate_of_change`

**Model yang cocok:**
- DBSCAN (deteksi anomali operasional vs normal)
- Isolation Forest untuk anomaly detection
- K-Means untuk "mode operasi" (idle, running, overheating)

---

### 💊 Medis/Klinis

**Karakteristik data yang umum:**
- Nilai lab: `blood_pressure`, `glucose`, `cholesterol`, dll.
- Campuran fitur kontinu dan binary (punya kondisi X atau tidak)
- Missing bisa bermakna klinis

**Keputusan kritikal:**
```
PERHATIAN EKSTRA: di domain medis, salah penanganan outlier bisa fatal!

outlier nilai lab?
├── Di luar range referensi klinis (mis: BP = 180/120)
│   └── → INI BERMAKNA! Jangan hapus. Ini pasien hipertensi kritis.
├── Clearly impossible (age = 250, BP = 0)
│   └── → Data entry error → replace NaN → impute
└── Distribusi bimodal (mis: glukosa ada 2 puncak)
    └── → Kemungkinan ada kelompok diabetik vs non-diabetik → GMM!
```

**Preprocessing yang disarankan:**
- Iterative Imputer (bukan SimpleImputer) — fitur medis saling berkorelasi
- Flag is_missing untuk nilai yang mungkin MNAR
- StandardScaler atau RobustScaler
- JANGAN log-transform tanpa alasan klinis

---

### 💰 Keuangan/Bank

**Karakteristik data yang umum:**
- `balance`, `transaction_amount`: sangat right-skewed (distribusi Pareto)
- `credit_score`: mendekati normal (range 300-850)
- `default` status: imbalanced (lebih sedikit yang default)

**Keputusan kritikal:**
```
outlier saldo/transaksi besar?
├── Nasabah wealth management → PERTAHANKAN, segmen tersendiri
├── Transaksi mencurigakan (anomali pola) → PERTAHANKAN untuk fraud cluster
└── JANGAN hapus outlier di keuangan tanpa review!
```

**Preprocessing yang disarankan:**
- Log1p transform untuk `balance`, `transaction_amount`
- StandardScaler setelah transform
- MinMaxScaler untuk `credit_score` (sudah range 300-850)
- Missing: sangat jarang di data keuangan formal

---

### 📊 Marketing/CRM

**Karakteristik data yang umum:**
- Mix fitur demografis (age, income, gender) + perilaku (clicks, purchases)
- `campaign_response`: binary
- `last_engagement_days`: right-skewed

**Keputusan kritikal:**
```
Tujuan utama clustering marketing:
→ Bukan "kelompok matematika" tapi "kelompok actionable"
→ Tiap cluster harus bisa dijawab: "mau diapain cluster ini?"
→ Champions → reward program
→ At-risk → win-back campaign
→ New customers → onboarding campaign
```

**Preprocessing yang disarankan:**
- Encoding binary untuk gender, kategori produk
- RFM engineering sebelum clustering (bukan pakai kolom raw)
- StandardScaler setelah RFM

---

## Tabel Quick Reference: Domain → Model Rekomendasi

| Domain | Outlier penting? | Missing type | Model Primer | Model Alternatif |
|--------|-----------------|--------------|--------------|-----------------|
| Asuransi | YA (risiko/fraud) | MAR/MNAR | DBSCAN / HDBSCAN | K-Means (setelah log) |
| Retail | YA (VIP) | MAR (MCAR kecil) | K-Means + RFM | HDBSCAN |
| IoT Sensor | TIDAK (noise) | MCAR | K-Means | DBSCAN |
| Medis | YA (kondisi kritis) | MAR/MNAR | GMM | Agglomerative |
| Keuangan | YA (nasabah besar/fraud) | Jarang | K-Means / DBSCAN | GMM |
| Marketing | Sebagian (VIP) | MCAR/MAR | K-Means + RFM | HDBSCAN |
| HR | Sebagian (top performer) | MAR | K-Means | Agglomerative |

---

## Pertanyaan Checklist Saat Dapat Dataset Baru

Tanyakan ini ke diri sendiri sebelum koding:

1. **Domain ini apa?** → Lihat tabel di atas
2. **Apa tujuan bisnis clusteringnya?** → Segmentasi? Anomali? Profiling?
3. **Outlier berarti bisnis atau noise?** → Tergantung domain
4. **Apakah missing value punya makna?** → Bisa jadi fitur!
5. **Apakah ada fitur yang perlu di-engineer?** → RFM? Rasio? Aggregasi?
6. **Berapa cluster yang masuk akal?** → Domain knowledge, bukan hanya Elbow method
7. **Bagaimana kamu akan labeli tiap cluster?** → Siapkan narasi bisnis
