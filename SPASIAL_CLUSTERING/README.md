# 🗺️ SPASIAL CLUSTERING — Panduan Lengkap

## Kapan Fitur Spasial Muncul di Kompetisi?

Fitur spasial (Latitude/Longitude) muncul ketika:
1. Dataset pelanggan dengan alamat/koordinat toko
2. Data pengiriman atau logistik (titik pickup/dropoff)
3. Data sensor IoT dengan lokasi pemasangan
4. Data ulasan restoran/tempat wisata
5. Studi kasus geosegmentasi pelanggan bank atau retailer

---

## Perbedaan: Koordinat sebagai FITUR vs VISUALISASI

### Koordinat sebagai FITUR CLUSTERING
- Lat/Long DIMASUKKAN ke algoritma clustering sebagai fitur
- Tujuan: kelompokkan berdasarkan LOKASI GEOGRAFIS
- Contoh: "Cluster pelanggan berdasarkan area tempat tinggal mereka"
- Algoritma terbaik: **DBSCAN dengan metric Haversine**
- Jangan scaling Lat/Long sembarangan (lihat peringatan di bawah)

### Koordinat hanya sebagai VISUALISASI
- Lat/Long TIDAK dimasukkan ke clustering
- Clustering dilakukan pada fitur lain (usia, pendapatan, dsb)
- Koordinat hanya dipakai untuk MEMVISUALISASIKAN HASIL clustering di peta
- Contoh: "Visualisasi sebaran cluster pelanggan VIP di peta kota"

---

## Decision Tree: Ada Kolom Lat/Long? Apa yang Harus Dilakukan?

```
Ada kolom Lat/Long?
├── TIDAK → Abaikan, lanjut clustering biasa
└── YA
    ├── Apakah TUJUAN clustering adalah segmentasi GEOGRAFIS?
    │   ├── YA → Pakai Lat/Long SEBAGAI FITUR
    │   │         → Gunakan DBSCAN dengan metric='haversine'
    │   │         → Input dalam RADIAN (bukan derajat)
    │   │         → eps dalam satuan RADIAN (bukan meter atau derajat)
    │   │
    │   └── TIDAK → Pakai fitur non-spasial untuk clustering
    │               → Gunakan Lat/Long hanya untuk visualisasi di peta
    │
    └── Apakah ada fitur LAIN selain Lat/Long? (Age, Income, dsb)
        ├── YA → Pertimbangkan: apakah spasial atau non-spasial yang jadi tujuan utama?
        │        → Atau gabungkan? (hati-hati dengan skala!)
        └── TIDAK → Hanya fitur spasial → wajib DBSCAN Haversine
```

---

## Peringatan Umum: Jangan Scale Lat/Long Sembarangan!

### Masalah StandardScaler pada Lat/Long

```python
# ❌ SALAH — JANGAN LAKUKAN INI!
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[['Latitude', 'Longitude']])
km = KMeans().fit(X_scaled)
# Masalah: cluster menjadi oval, bukan representasi jarak fisik
```

**Kenapa salah?**
- 1 derajat Latitude ≈ 111 km (konstan)
- 1 derajat Longitude ≈ 111 km × cos(Latitude) → BERVARIASI dengan latitude!
- Di Surabaya (Lat -7°): 1° Long ≈ 110 km
- Di dekat kutub (Lat 80°): 1° Long ≈ 19 km
- StandardScaler tidak memperhitungkan ini → distorsi geometri!

### Kapan Scaling Lat/Long Boleh Dilakukan?
1. **Area sangat kecil** (dalam 1 kota, < 50 km): Euclidean distance cukup ok, tapi tetap tidak ideal
2. **Proyeksi koordinat** sudah dilakukan ke meter (UTM, dsb): scaling ok
3. **Hanya untuk visualisasi**, bukan input clustering: bebas

### Solusi yang Benar:
- **DBSCAN Haversine**: input koordinat dalam RADIAN, eps dalam RADIAN
- **BallTree dengan Haversine**: untuk K-Means lokal
- **Proyeksi UTM**: konversi ke meter terlebih dahulu, lalu scaling normal

---

## Isi Folder

| Folder | Topik |
|--------|-------|
| `01_dasar_koordinat/` | Konsep Lat/Long, Haversine distance, konversi satuan |
| `02_dbscan_spasial/` | DBSCAN dengan metric Haversine, perbandingan Euclidean vs Haversine |
| `03_visualisasi_peta/` | Folium, Plotly Mapbox, GeoPandas dasar |
| `04_pipeline_lengkap/` | Pipeline end-to-end data spasial + atribut bisnis |

---

## Quick Reference

```python
# Konversi derajat ke radian
import numpy as np
lat_rad = np.radians(lat_derajat)
lon_rad = np.radians(lon_derajat)
X_radian = np.column_stack([lat_rad, lon_rad])

# eps dalam radian dari meter
RADIUS_METER = 2000  # 2 km
EARTH_RADIUS = 6371000  # meter
eps = RADIUS_METER / EARTH_RADIUS  # sekitar 0.000314 radian

# Jalankan DBSCAN Haversine
from sklearn.cluster import DBSCAN
db = DBSCAN(eps=eps, min_samples=5, metric='haversine', algorithm='ball_tree')
labels = db.fit_predict(X_radian)
```
