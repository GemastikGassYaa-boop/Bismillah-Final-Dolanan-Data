"""
Download atau simulasi dataset Mall Customers.

Dataset ini SANGAT BAGUS untuk latihan clustering karena:
- Ukuran kecil (200 baris) → mudah di-debug saat lomba
- Fitur jelas secara bisnis: Age, Income, Spending Score
- Ada pola cluster alami yang bisa ditemukan secara visual
- Klasik untuk demonstrasi K-Means
"""

import os
import numpy as np
import pandas as pd
import requests

# ℹ️ INFO: URL dataset mall customers dari GitHub
URL = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/mall_customers.csv"
SAVE_PATH = os.path.join(os.path.dirname(__file__), "data.csv")


def coba_download(url: str) -> pd.DataFrame | None:
    """Coba download dataset dari URL. Return None jika gagal."""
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


def buat_simulasi_mall_customers() -> pd.DataFrame:
    """
    Buat simulasi dataset Mall Customers yang SANGAT realistis.
    Ada 5 cluster alami seperti data aslinya:
      1. Low income, low spending (hemat tapi miskin)
      2. Low income, high spending (boros meski miskin)
      3. Middle income, middle spending (standar)
      4. High income, low spending (kaya tapi hemat)
      5. High income, high spending (kaya dan boros) ← target marketing!
    """
    print("🔧 Membuat data simulasi realistis...")
    np.random.seed(42)

    # Cluster 1: Low income, low spending
    n1 = 40
    c1_income = np.random.normal(25, 5, n1).clip(15, 40)
    c1_spending = np.random.normal(20, 8, n1).clip(1, 40)
    c1_age = np.random.normal(45, 10, n1).clip(20, 70)
    c1_gender = np.random.choice(["Male", "Female"], n1, p=[0.5, 0.5])

    # Cluster 2: Low income, high spending
    n2 = 35
    c2_income = np.random.normal(25, 5, n2).clip(15, 40)
    c2_spending = np.random.normal(75, 10, n2).clip(60, 99)
    c2_age = np.random.normal(25, 5, n2).clip(18, 35)
    c2_gender = np.random.choice(["Male", "Female"], n2, p=[0.3, 0.7])

    # Cluster 3: Middle income, middle spending
    n3 = 50
    c3_income = np.random.normal(55, 8, n3).clip(40, 70)
    c3_spending = np.random.normal(50, 12, n3).clip(30, 70)
    c3_age = np.random.normal(40, 12, n3).clip(20, 65)
    c3_gender = np.random.choice(["Male", "Female"], n3, p=[0.5, 0.5])

    # Cluster 4: High income, low spending
    n4 = 38
    c4_income = np.random.normal(85, 10, n4).clip(65, 110)
    c4_spending = np.random.normal(18, 7, n4).clip(1, 35)
    c4_age = np.random.normal(50, 8, n4).clip(35, 70)
    c4_gender = np.random.choice(["Male", "Female"], n4, p=[0.6, 0.4])

    # Cluster 5: High income, high spending ← ini target utama!
    n5 = 37
    c5_income = np.random.normal(85, 10, n5).clip(65, 137)
    c5_spending = np.random.normal(80, 8, n5).clip(65, 100)
    c5_age = np.random.normal(30, 7, n5).clip(18, 45)
    c5_gender = np.random.choice(["Male", "Female"], n5, p=[0.35, 0.65])

    # Gabungkan semua cluster
    n_total = n1 + n2 + n3 + n4 + n5
    df = pd.DataFrame({
        "CustomerID": range(1, n_total + 1),
        "Gender": np.concatenate([c1_gender, c2_gender, c3_gender, c4_gender, c5_gender]),
        "Age": np.concatenate([c1_age, c2_age, c3_age, c4_age, c5_age]).astype(int),
        "Annual Income (k$)": np.concatenate([c1_income, c2_income, c3_income, c4_income, c5_income]).astype(int),
        "Spending Score (1-100)": np.concatenate([c1_spending, c2_spending, c3_spending, c4_spending, c5_spending]).astype(int),
    })

    # ⚠️ PERHATIKAN: Shuffle agar urutan tidak mencerminkan cluster
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df["CustomerID"] = range(1, len(df) + 1)
    print(f"✅ Simulasi selesai: {len(df)} baris, 5 cluster alami")
    return df


def main():
    # Coba download dulu
    df = coba_download(URL)

    # Kalau gagal, pakai simulasi
    if df is None:
        df = buat_simulasi_mall_customers()

    # Simpan ke CSV
    df.to_csv(SAVE_PATH, index=False)
    print(f"\n💾 Data disimpan ke: {SAVE_PATH}")

    # Tampilkan info dasar
    print(f"\n{'='*50}")
    print(f"📊 INFORMASI DATASET MALL CUSTOMERS")
    print(f"{'='*50}")
    print(f"Shape       : {df.shape[0]} baris × {df.shape[1]} kolom")
    print(f"Kolom       : {list(df.columns)}")
    print(f"\nMissing values:")
    print(df.isnull().sum())
    print(f"\n5 baris pertama:")
    print(df.head())
    print(f"\nStatistik deskriptif:")
    print(df.describe())


if __name__ == "__main__":
    main()
