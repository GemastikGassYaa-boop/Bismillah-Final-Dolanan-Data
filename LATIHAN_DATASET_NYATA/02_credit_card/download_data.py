"""
Download atau simulasi dataset Credit Card Customer Segmentation.

Dataset ini BAGUS untuk latihan karena:
- Ukuran medium (~8950 baris, 18 fitur)
- Ada MISSING VALUES nyata (CREDIT_LIMIT, MINIMUM_PAYMENTS)
- Fitur bervariasi: frekuensi, jumlah, rasio
- Distribusi sangat skewed → perlu log transform atau robust scaler
- Cocok latihan preprocessing intensif sebelum clustering
- Menantang: banyak fitur korelasi tinggi (perlu dimensionality reduction)
"""

import os
import numpy as np
import pandas as pd
import requests

URL = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/credit_card.csv"
SAVE_PATH = os.path.join(os.path.dirname(__file__), "data.csv")

# 🔥 TRICK: Kolom asli dataset credit card
KOLOM = [
    "CUST_ID", "BALANCE", "BALANCE_FREQUENCY", "PURCHASES",
    "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES", "CASH_ADVANCE",
    "PURCHASES_FREQUENCY", "ONEOFF_PURCHASES_FREQUENCY",
    "PURCHASES_INSTALLMENTS_FREQUENCY", "CASH_ADVANCE_FREQUENCY",
    "CASH_ADVANCE_TRX", "PURCHASES_TRX", "CREDIT_LIMIT",
    "PAYMENTS", "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT", "TENURE"
]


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


def buat_simulasi_credit_card(n=8950) -> pd.DataFrame:
    """
    Simulasi data credit card dengan pola cluster nyata:
    - Cluster 'Inactive': balance rendah, pembelian minimal
    - Cluster 'Installments user': beli cicilan banyak, cash advance jarang
    - Cluster 'Cash advance user': banyak cash advance, pembelian sedikit
    - Cluster 'High spender': pembelian tinggi, kredit tinggi
    """
    print("🔧 Membuat simulasi credit card (realistis dengan missing values)...")
    np.random.seed(42)

    n1 = int(n * 0.30)  # Inactive users
    n2 = int(n * 0.35)  # Installment users
    n3 = int(n * 0.20)  # Cash advance users
    n4 = n - n1 - n2 - n3  # High spenders

    records = []

    # Cluster 1: Inactive — balance rendah, jarang transaksi
    for _ in range(n1):
        balance = abs(np.random.normal(200, 150))
        records.append({
            "BALANCE": round(balance, 2),
            "BALANCE_FREQUENCY": round(np.random.uniform(0.1, 0.5), 2),
            "PURCHASES": round(abs(np.random.normal(100, 80)), 2),
            "ONEOFF_PURCHASES": round(abs(np.random.normal(80, 70)), 2),
            "INSTALLMENTS_PURCHASES": round(abs(np.random.normal(20, 30)), 2),
            "CASH_ADVANCE": 0.0,
            "PURCHASES_FREQUENCY": round(np.random.uniform(0.0, 0.3), 2),
            "ONEOFF_PURCHASES_FREQUENCY": round(np.random.uniform(0.0, 0.3), 2),
            "PURCHASES_INSTALLMENTS_FREQUENCY": round(np.random.uniform(0.0, 0.2), 2),
            "CASH_ADVANCE_FREQUENCY": 0.0,
            "CASH_ADVANCE_TRX": 0,
            "PURCHASES_TRX": int(np.random.randint(0, 5)),
            "CREDIT_LIMIT": round(abs(np.random.normal(3000, 1000)), 0),
            "PAYMENTS": round(abs(np.random.normal(400, 200)), 2),
            "MINIMUM_PAYMENTS": round(abs(np.random.normal(200, 100)), 2),
            "PRC_FULL_PAYMENT": round(np.random.uniform(0.5, 1.0), 2),
            "TENURE": int(np.random.randint(6, 13)),
        })

    # Cluster 2: Installment users — pembelian cicilan dominan
    for _ in range(n2):
        installs = abs(np.random.normal(1500, 800))
        records.append({
            "BALANCE": round(abs(np.random.normal(800, 400)), 2),
            "BALANCE_FREQUENCY": round(np.random.uniform(0.5, 1.0), 2),
            "PURCHASES": round(installs + abs(np.random.normal(200, 100)), 2),
            "ONEOFF_PURCHASES": round(abs(np.random.normal(200, 150)), 2),
            "INSTALLMENTS_PURCHASES": round(installs, 2),
            "CASH_ADVANCE": 0.0,
            "PURCHASES_FREQUENCY": round(np.random.uniform(0.5, 1.0), 2),
            "ONEOFF_PURCHASES_FREQUENCY": round(np.random.uniform(0.1, 0.5), 2),
            "PURCHASES_INSTALLMENTS_FREQUENCY": round(np.random.uniform(0.5, 1.0), 2),
            "CASH_ADVANCE_FREQUENCY": 0.0,
            "CASH_ADVANCE_TRX": 0,
            "PURCHASES_TRX": int(np.random.randint(10, 40)),
            "CREDIT_LIMIT": round(abs(np.random.normal(5000, 2000)), 0),
            "PAYMENTS": round(abs(np.random.normal(2000, 800)), 2),
            "MINIMUM_PAYMENTS": round(abs(np.random.normal(500, 200)), 2),
            "PRC_FULL_PAYMENT": round(np.random.uniform(0.1, 0.5), 2),
            "TENURE": int(np.random.randint(10, 13)),
        })

    # Cluster 3: Cash advance users — dominan tarik tunai
    for _ in range(n3):
        cash = abs(np.random.normal(3000, 1500))
        records.append({
            "BALANCE": round(abs(np.random.normal(3500, 1000)), 2),
            "BALANCE_FREQUENCY": round(np.random.uniform(0.7, 1.0), 2),
            "PURCHASES": round(abs(np.random.normal(100, 100)), 2),
            "ONEOFF_PURCHASES": round(abs(np.random.normal(50, 80)), 2),
            "INSTALLMENTS_PURCHASES": round(abs(np.random.normal(50, 50)), 2),
            "CASH_ADVANCE": round(cash, 2),
            "PURCHASES_FREQUENCY": round(np.random.uniform(0.0, 0.3), 2),
            "ONEOFF_PURCHASES_FREQUENCY": round(np.random.uniform(0.0, 0.2), 2),
            "PURCHASES_INSTALLMENTS_FREQUENCY": round(np.random.uniform(0.0, 0.2), 2),
            "CASH_ADVANCE_FREQUENCY": round(np.random.uniform(0.4, 1.0), 2),
            "CASH_ADVANCE_TRX": int(np.random.randint(5, 20)),
            "PURCHASES_TRX": int(np.random.randint(0, 5)),
            "CREDIT_LIMIT": round(abs(np.random.normal(6000, 2000)), 0),
            "PAYMENTS": round(abs(np.random.normal(1500, 700)), 2),
            "MINIMUM_PAYMENTS": round(abs(np.random.normal(800, 400)), 2),
            "PRC_FULL_PAYMENT": round(np.random.uniform(0.0, 0.2), 2),
            "TENURE": int(np.random.randint(8, 13)),
        })

    # Cluster 4: High spenders — belanja tinggi, kredit besar
    for _ in range(n4):
        purchases = abs(np.random.normal(10000, 4000))
        records.append({
            "BALANCE": round(abs(np.random.normal(2000, 1000)), 2),
            "BALANCE_FREQUENCY": round(np.random.uniform(0.8, 1.0), 2),
            "PURCHASES": round(purchases, 2),
            "ONEOFF_PURCHASES": round(purchases * np.random.uniform(0.4, 0.7), 2),
            "INSTALLMENTS_PURCHASES": round(purchases * np.random.uniform(0.3, 0.6), 2),
            "CASH_ADVANCE": round(abs(np.random.normal(200, 300)), 2),
            "PURCHASES_FREQUENCY": round(np.random.uniform(0.8, 1.0), 2),
            "ONEOFF_PURCHASES_FREQUENCY": round(np.random.uniform(0.5, 1.0), 2),
            "PURCHASES_INSTALLMENTS_FREQUENCY": round(np.random.uniform(0.5, 1.0), 2),
            "CASH_ADVANCE_FREQUENCY": round(np.random.uniform(0.0, 0.2), 2),
            "CASH_ADVANCE_TRX": int(np.random.randint(0, 3)),
            "PURCHASES_TRX": int(np.random.randint(30, 100)),
            "CREDIT_LIMIT": round(abs(np.random.normal(12000, 4000)), 0),
            "PAYMENTS": round(abs(np.random.normal(8000, 3000)), 2),
            "MINIMUM_PAYMENTS": round(abs(np.random.normal(600, 300)), 2),
            "PRC_FULL_PAYMENT": round(np.random.uniform(0.3, 0.9), 2),
            "TENURE": int(np.random.randint(10, 13)),
        })

    df = pd.DataFrame(records)

    # Tambahkan CUST_ID
    df.insert(0, "CUST_ID", [f"C{str(i).zfill(5)}" for i in range(10001, 10001 + len(df))])

    # ⚠️ PERHATIKAN: Missing values nyata seperti data asli
    # CREDIT_LIMIT: ~1 baris missing
    idx_cl = df.sample(1, random_state=1).index
    df.loc[idx_cl, "CREDIT_LIMIT"] = np.nan

    # MINIMUM_PAYMENTS: ~313 baris missing (sekitar 3.5%)
    idx_mp = df.sample(int(n * 0.035), random_state=2).index
    df.loc[idx_mp, "MINIMUM_PAYMENTS"] = np.nan

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"✅ Simulasi selesai: {len(df)} baris, 4 cluster, ada missing values")
    return df


def main():
    df = coba_download(URL)
    if df is None:
        df = buat_simulasi_credit_card()

    df.to_csv(SAVE_PATH, index=False)
    print(f"\n💾 Data disimpan ke: {SAVE_PATH}")
    print(f"\n{'='*55}")
    print(f"📊 INFORMASI DATASET CREDIT CARD")
    print(f"{'='*55}")
    print(f"Shape       : {df.shape[0]} baris × {df.shape[1]} kolom")
    print(f"Kolom       : {list(df.columns)}")
    print(f"\nMissing values:")
    missing = df.isnull().sum()
    print(missing[missing > 0])
    print(f"\n5 baris pertama:")
    print(df.head())
    print(f"\nStatistik deskriptif (kolom numerik):")
    print(df.describe().round(2))


if __name__ == "__main__":
    main()
