"""
Download atau simulasi subset dataset Online Retail.

Dataset ini PALING MENANTANG karena:
- Data transaksi mentah (bukan agregat) → perlu RFM engineering dulu!
- Ada baris yang perlu dibuang: Quantity < 0 (return), CustomerID NaN
- StockCode unik bervariasi: produk sungguhan, biaya pengiriman, diskon, dll
- Perlu agregasi per CustomerID sebelum bisa di-cluster
- Ini latihan pipeline TERPANJANG dari 4 dataset ini
- Realistis: data yang kamu dapat di lomba sering dalam format ini
"""

import os
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta

URL = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/online_retail.csv"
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


def buat_simulasi_online_retail(n_customers=500, n_transactions=4000) -> pd.DataFrame:
    """
    Simulasi data transaksi retail online.

    Dibuat realistis dengan:
    - CustomerID dengan missing values (~25%)
    - Quantity negatif (retur barang) ~5%
    - Tanggal transaksi dalam rentang 1 tahun
    - Pola RFM yang berbeda antar tipe pelanggan
    """
    print("🔧 Membuat simulasi online retail (format transaksi mentah)...")
    np.random.seed(42)

    # 🔥 TRICK: Deskripsi produk nyata-nyata (bukan lorem ipsum)
    produk_daftar = [
        ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 2.55),
        ("71053", "WHITE METAL LANTERN", 3.39),
        ("84406B", "CREAM CUPID HEARTS COAT HANGER", 2.75),
        ("84029G", "KNITTED UNION FLAG HOT WATER BOTTLE", 3.39),
        ("84029E", "RED WOOLLY HOTTIE WHITE HEART.", 3.39),
        ("22752", "SET 7 BABUSHKA NESTING BOXES", 7.65),
        ("21730", "GLASS STAR FROSTED T-LIGHT HOLDER", 4.25),
        ("22633", "HAND WARMER UNION JACK", 1.85),
        ("22632", "HAND WARMER RED POLKA DOT", 1.85),
        ("85099B", "JUMBO BAG RED RETROSPOT", 1.65),
        ("85099C", "JUMBO BAG BAROQUE BLACK WHITE", 1.65),
        ("21212", "PACK OF 72 RETROSPOT CAKE CASES", 0.55),
        ("22423", "REGENCY CAKESTAND 3 TIER", 12.75),
        ("47566", "PARTY BUNTING", 4.95),
        ("85048", "15CM CHRISTMAS GLASS BALL 20 LIGHTS", 6.95),
        ("23084", "RABBIT NIGHT LIGHT", 1.85),
        ("22197", "SMALL POPCORN HOLDER", 0.72),
        ("82494L", "WOOD BLACK PHONE FRAME", 1.25),
        ("21774", "DECORATIVE CATS BATHROOM SET", 2.95),
        ("22556", "PLASTERS IN TIN WOODLAND ANIMALS", 1.65),
    ]

    # Tipe pelanggan dengan perilaku berbeda untuk RFM
    tipe_pelanggan = {
        "premium": {"n": int(n_customers * 0.15), "freq": (15, 30), "spend": (50, 200)},
        "regular": {"n": int(n_customers * 0.40), "freq": (5, 15), "spend": (20, 80)},
        "occasional": {"n": int(n_customers * 0.30), "freq": (2, 6), "spend": (10, 40)},
        "lapsed": {"n": n_customers - int(n_customers * 0.85), "freq": (1, 3), "spend": (5, 25)},
    }

    customer_ids = []
    for tipe, params in tipe_pelanggan.items():
        n = params["n"]
        customer_ids.extend(range(len(customer_ids) + 12000, len(customer_ids) + 12000 + n))

    tanggal_mulai = datetime(2010, 12, 1)
    tanggal_akhir = datetime(2011, 12, 9)
    rentang_hari = (tanggal_akhir - tanggal_mulai).days

    records = []
    invoice_counter = 536365
    all_customers = list(customer_ids)

    # ℹ️ INFO: Generate transaksi per pelanggan sesuai tipe
    customer_tipe_list = []
    for tipe, params in tipe_pelanggan.items():
        customer_tipe_list.extend([tipe] * params["n"])

    for cust_idx, (cust_id, tipe) in enumerate(zip(all_customers, customer_tipe_list)):
        params = tipe_pelanggan[tipe]
        n_transaksi = np.random.randint(*params["freq"])

        # Lapsed customers: transaksi lama (recency buruk)
        if tipe == "lapsed":
            max_hari = rentang_hari - 180
        else:
            max_hari = rentang_hari

        for _ in range(n_transaksi):
            invoice_no = str(invoice_counter)
            invoice_counter += 1

            hari_acak = np.random.randint(0, max_hari)
            tanggal = tanggal_mulai + timedelta(days=hari_acak)
            jam = np.random.randint(8, 20)
            menit = np.random.randint(0, 60)
            invoice_date = tanggal.strftime(f"%m/%d/%Y {jam:02d}:{menit:02d}")

            # Pilih 1-5 produk per invoice
            n_items = np.random.randint(1, 6)
            produk_terpilih = np.random.choice(len(produk_daftar), n_items, replace=False)

            for p_idx in produk_terpilih:
                stock_code, desc, unit_price = produk_daftar[p_idx]
                quantity = np.random.randint(1, 12) * np.random.choice([1, 2, 6, 12])

                records.append({
                    "InvoiceNo": invoice_no,
                    "StockCode": stock_code,
                    "Description": desc,
                    "Quantity": quantity,
                    "InvoiceDate": invoice_date,
                    "UnitPrice": round(unit_price * np.random.uniform(0.9, 1.1), 2),
                    "CustomerID": cust_id,
                    "Country": np.random.choice(
                        ["United Kingdom", "Germany", "France", "EIRE", "Spain"],
                        p=[0.85, 0.05, 0.05, 0.03, 0.02]
                    ),
                })

    df = pd.DataFrame(records)

    # ⚠️ PERHATIKAN: Tambahkan missing CustomerID (~25% transaksi)
    idx_missing = df.sample(frac=0.25, random_state=10).index
    df.loc[idx_missing, "CustomerID"] = np.nan

    # Tambahkan retur (Quantity negatif, InvoiceNo mulai C)
    n_retur = int(len(df) * 0.05)
    idx_retur = df.sample(n_retur, random_state=11).index
    df.loc[idx_retur, "InvoiceNo"] = "C" + df.loc[idx_retur, "InvoiceNo"]
    df.loc[idx_retur, "Quantity"] = -df.loc[idx_retur, "Quantity"]

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"✅ Simulasi selesai: {len(df)} transaksi, {df['CustomerID'].nunique():.0f} customer unik")
    print(f"   Missing CustomerID: {df['CustomerID'].isna().sum()} baris")
    print(f"   Retur (Qty negatif): {(df['Quantity'] < 0).sum()} baris")
    return df


def main():
    df = coba_download(URL)
    if df is None:
        df = buat_simulasi_online_retail()

    # Ambil subset agar tidak terlalu besar
    if len(df) > 10000:
        print(f"📌 Mengambil subset 10000 baris dari {len(df)} baris total...")
        df = df.sample(10000, random_state=42).reset_index(drop=True)

    df.to_csv(SAVE_PATH, index=False)
    print(f"\n💾 Data disimpan ke: {SAVE_PATH}")
    print(f"\n{'='*55}")
    print(f"📊 INFORMASI DATASET ONLINE RETAIL")
    print(f"{'='*55}")
    print(f"Shape       : {df.shape[0]} baris × {df.shape[1]} kolom")
    print(f"Kolom       : {list(df.columns)}")
    print(f"\nMissing values:")
    print(df.isnull().sum())
    print(f"\n5 baris pertama:")
    print(df.head())
    print(f"\n⚠️ PENTING: Dataset ini perlu RFM engineering sebelum clustering!")
    print(f"   Aggregate per CustomerID: Recency, Frequency, Monetary")


if __name__ == "__main__":
    main()
