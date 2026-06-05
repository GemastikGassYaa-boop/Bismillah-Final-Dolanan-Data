"""
Download atau simulasi dataset Wholesale Customers.

Dataset ini BAGUS untuk latihan karena:
- Ukuran kecil (440 baris, 8 kolom)
- Data penjualan B2B tahunan per kategori produk
- Distribusi sangat skewed → wajib log transform!
- Ada fitur kategorikal: Channel (1=Horeca, 2=Retail) dan Region (1,2,3)
- Bagus untuk latihan: apakah segmentasi pelanggan berguna untuk bisnis B2B?
- UCI ML Repository — data penelitian sungguhan, bukan mainan
"""

import os
import numpy as np
import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv"
SAVE_PATH = os.path.join(os.path.dirname(__file__), "data.csv")


def coba_download(url: str):
    try:
        print(f"⏳ Mencoba download dari: {url}")
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        from io import StringIO
        df = pd.read_csv(StringIO(resp.text))
        print("✅ Download berhasil!")
        return df
    except Exception as e:
        print(f"⚠️ Download gagal: {e}")
        return None


def buat_simulasi_wholesale(n=440) -> pd.DataFrame:
    """
    Simulasi Wholesale Customers.
    Tiga tipe pelanggan grosir:
    - Horeca (Hotel/Restaurant/Cafe): Fresh tinggi, Grocery sedang
    - Retail besar: Grocery tinggi, Detergents tinggi
    - Retail kecil: semua kategori rendah
    """
    print("🔧 Membuat simulasi wholesale customers (distribusi log-normal)...")
    np.random.seed(42)

    # ℹ️ INFO: Wholesale data memakai distribusi log-normal (skewed kanan)
    def lognorm(mean, sigma, size):
        return np.random.lognormal(np.log(mean), sigma, size).astype(int)

    n_horeca = int(n * 0.60)   # Channel 1: Horeca
    n_retail_besar = int(n * 0.25)  # Channel 2 besar
    n_retail_kecil = n - n_horeca - n_retail_besar  # Channel 2 kecil

    records = []

    # Horeca: Fresh tinggi (sayuran/daging segar), Milk sedang, Grocery rendah
    for _ in range(n_horeca):
        records.append({
            "Channel": 1,
            "Region": int(np.random.choice([1, 2, 3], p=[0.3, 0.5, 0.2])),
            "Fresh": lognorm(12000, 0.8, 1)[0],
            "Milk": lognorm(2000, 0.7, 1)[0],
            "Grocery": lognorm(2500, 0.7, 1)[0],
            "Frozen": lognorm(2000, 0.9, 1)[0],
            "Detergents_Paper": lognorm(400, 0.8, 1)[0],
            "Delicassen": lognorm(1000, 1.0, 1)[0],
        })

    # Retail besar: Grocery tinggi, Detergents tinggi, Fresh rendah
    for _ in range(n_retail_besar):
        records.append({
            "Channel": 2,
            "Region": int(np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2])),
            "Fresh": lognorm(2000, 0.7, 1)[0],
            "Milk": lognorm(8000, 0.6, 1)[0],
            "Grocery": lognorm(15000, 0.6, 1)[0],
            "Frozen": lognorm(1200, 0.7, 1)[0],
            "Detergents_Paper": lognorm(8000, 0.7, 1)[0],
            "Delicassen": lognorm(1500, 0.9, 1)[0],
        })

    # Retail kecil: semua rendah
    for _ in range(n_retail_kecil):
        records.append({
            "Channel": 2,
            "Region": int(np.random.choice([1, 2, 3], p=[0.3, 0.4, 0.3])),
            "Fresh": lognorm(3000, 0.6, 1)[0],
            "Milk": lognorm(3000, 0.6, 1)[0],
            "Grocery": lognorm(5000, 0.6, 1)[0],
            "Frozen": lognorm(800, 0.7, 1)[0],
            "Detergents_Paper": lognorm(2000, 0.7, 1)[0],
            "Delicassen": lognorm(700, 0.9, 1)[0],
        })

    df = pd.DataFrame(records)

    # ⚠️ PERHATIKAN: Tambahkan outlier nyata (ada pedagang besar yang belinya jauh di atas rata-rata)
    idx_outlier = np.random.choice(len(df), size=5, replace=False)
    df.loc[idx_outlier, "Fresh"] = df.loc[idx_outlier, "Fresh"] * np.random.uniform(5, 10, 5)
    df.loc[idx_outlier, "Grocery"] = df.loc[idx_outlier, "Grocery"] * np.random.uniform(5, 10, 5)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"✅ Simulasi selesai: {len(df)} baris, distribusi log-normal + outlier realistis")
    return df


def main():
    df = coba_download(URL)
    if df is None:
        df = buat_simulasi_wholesale()

    df.to_csv(SAVE_PATH, index=False)
    print(f"\n💾 Data disimpan ke: {SAVE_PATH}")
    print(f"\n{'='*55}")
    print(f"📊 INFORMASI DATASET WHOLESALE CUSTOMERS")
    print(f"{'='*55}")
    print(f"Shape       : {df.shape[0]} baris × {df.shape[1]} kolom")
    print(f"Kolom       : {list(df.columns)}")
    print(f"\nMissing values:")
    print(df.isnull().sum())
    print(f"\n5 baris pertama:")
    print(df.head())
    print(f"\nDistribusi Channel:")
    if "Channel" in df.columns:
        print(df["Channel"].value_counts())
    print(f"\nStatistik deskriptif:")
    print(df.describe().round(0))


if __name__ == "__main__":
    main()
