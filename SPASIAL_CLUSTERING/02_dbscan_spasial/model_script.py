"""
DBSCAN Spasial — Script Siap Pakai untuk Lomba

Cara penggunaan:
  python model_script.py --input dataset/data.csv --eps_meter 2000 --min_samples 5

Fitur:
- DBSCAN dengan metric Haversine (benar secara geografis)
- Perbandingan dengan DBSCAN Euclidean (salah, untuk edukasi)
- Konversi eps dari meter ke radian otomatis
- Output: CSV dengan label cluster
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# Konstanta
EARTH_RADIUS_METER = 6371000


def muat_data(path_csv: str) -> pd.DataFrame:
    """Muat data dari CSV dan validasi kolom Lat/Long."""
    df = pd.read_csv(path_csv)
    kolom_wajib = ['Latitude', 'Longitude']
    for kol in kolom_wajib:
        if kol not in df.columns:
            raise ValueError(f"Kolom '{kol}' tidak ditemukan. Tersedia: {df.columns.tolist()}")
    print(f"✅ Data dimuat: {df.shape}")
    print(f"   Lat range: [{df['Latitude'].min():.4f}, {df['Latitude'].max():.4f}]")
    print(f"   Lon range: [{df['Longitude'].min():.4f}, {df['Longitude'].max():.4f}]")
    return df


def meter_ke_radian(meter: float) -> float:
    """Konversi jarak dalam meter ke radian (untuk eps DBSCAN Haversine)."""
    return meter / EARTH_RADIUS_METER


def radian_ke_meter(radian: float) -> float:
    """Konversi radian ke meter."""
    return radian * EARTH_RADIUS_METER


def dbscan_haversine(df: pd.DataFrame, eps_meter: float, min_samples: int) -> np.ndarray:
    """
    DBSCAN dengan metric Haversine — cara yang BENAR untuk data koordinat.

    ⭐ TUNING:
    - eps_meter: jarak maksimum dalam meter untuk dianggap satu neighborhood
      - Kota besar: 1000-5000 meter
      - Area luas: 5000-20000 meter
    - min_samples: minimum titik dalam neighborhood untuk jadi core point
      - Data dense: 10-30
      - Data sparse: 3-10

    ⚠️ PERHATIKAN: Input harus dalam RADIAN, bukan derajat!
    """
    # Konversi koordinat ke radian
    coords_rad = np.radians(df[['Latitude', 'Longitude']].values)

    # Konversi eps dari meter ke radian
    eps_radian = meter_ke_radian(eps_meter)
    print(f"\n📐 DBSCAN Haversine:")
    print(f"   eps = {eps_meter:.0f} meter = {eps_radian:.7f} radian")
    print(f"   min_samples = {min_samples}")

    # ℹ️ INFO: algorithm='ball_tree' wajib untuk metric='haversine'
    dbscan = DBSCAN(
        eps=eps_radian,
        min_samples=min_samples,
        metric='haversine',
        algorithm='ball_tree'
    )
    labels = dbscan.fit_predict(coords_rad)
    return labels


def dbscan_euclidean(df: pd.DataFrame, eps: float, min_samples: int) -> np.ndarray:
    """
    DBSCAN dengan Euclidean distance pada koordinat mentah.
    INI SALAH secara geografis — hanya untuk perbandingan edukasi!

    ⚠️ PERHATIKAN: eps di sini dalam satuan DERAJAT, bukan meter!
    """
    coords = df[['Latitude', 'Longitude']].values
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(coords)
    return labels


def evaluasi_cluster(X, labels, nama_model: str):
    """Hitung dan cetak metrik evaluasi clustering."""
    n_cluster = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    n_total = len(labels)

    print(f"\n📊 Evaluasi {nama_model}:")
    print(f"   Jumlah cluster: {n_cluster}")
    print(f"   Noise points  : {n_noise} ({n_noise/n_total*100:.1f}%)")

    if n_cluster > 1 and n_noise < n_total * 0.8:
        mask_valid = labels != -1
        try:
            sil = silhouette_score(X[mask_valid], labels[mask_valid])
            print(f"   Silhouette    : {sil:.4f}")
        except Exception:
            print("   Silhouette    : N/A (terlalu sedikit cluster valid)")
    return n_cluster, n_noise


def plot_perbandingan(df, labels_haversine, labels_euclid):
    """Visualisasi perbandingan hasil DBSCAN Haversine vs Euclidean."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, labels, judul in zip(
        axes,
        [labels_haversine, labels_euclid],
        ['DBSCAN Haversine (BENAR)', 'DBSCAN Euclidean (SALAH untuk geo)']
    ):
        scatter = ax.scatter(
            df['Longitude'],
            df['Latitude'],
            c=labels,
            cmap='tab10',
            s=60,
            alpha=0.8
        )
        plt.colorbar(scatter, ax=ax, label='Cluster (-1=noise)')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title(judul)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Perbandingan DBSCAN Haversine vs Euclidean', fontsize=13)
    plt.tight_layout()
    plt.savefig('perbandingan_dbscan.png', dpi=100, bbox_inches='tight')
    plt.show()
    print("📸 Plot disimpan ke perbandingan_dbscan.png")


def simpan_hasil(df: pd.DataFrame, labels_haversine, output_path='hasil_clustering.csv'):
    """Simpan hasil clustering ke CSV."""
    df_out = df.copy()
    df_out['Cluster_Haversine'] = labels_haversine

    # Tambahkan nama wilayah berdasarkan centroid cluster
    for cluster_id in sorted(set(labels_haversine)):
        if cluster_id == -1:
            df_out.loc[df_out['Cluster_Haversine'] == -1, 'Nama_Cluster'] = 'Noise'
        else:
            mask = df_out['Cluster_Haversine'] == cluster_id
            lat_c = df_out.loc[mask, 'Latitude'].mean()
            lon_c = df_out.loc[mask, 'Longitude'].mean()
            df_out.loc[mask, 'Centroid_Lat'] = round(lat_c, 6)
            df_out.loc[mask, 'Centroid_Lon'] = round(lon_c, 6)
            df_out.loc[mask, 'Nama_Cluster'] = f'Cluster_{cluster_id}'

    df_out.to_csv(output_path, index=False)
    print(f"\n💾 Hasil disimpan ke: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='DBSCAN Spasial dengan Haversine Distance')
    parser.add_argument('--input', default='dataset/data.csv', help='Path CSV input')
    parser.add_argument('--eps_meter', type=float, default=2000, help='Radius eps dalam meter')
    parser.add_argument('--min_samples', type=int, default=5, help='Minimum samples per cluster')
    parser.add_argument('--output', default='hasil_clustering.csv', help='Path CSV output')
    args = parser.parse_args()

    print('='*60)
    print('DBSCAN SPASIAL — Surabaya Customer Clustering')
    print('='*60)

    # Muat data
    df = muat_data(args.input)

    # DBSCAN Haversine (benar)
    labels_hav = dbscan_haversine(df, args.eps_meter, args.min_samples)

    # DBSCAN Euclidean (untuk perbandingan)
    # eps_derajat ≈ eps_meter / 111320 (kasar untuk Indonesia)
    eps_derajat = args.eps_meter / 111320
    labels_euclid = dbscan_euclidean(df, eps_derajat, args.min_samples)

    # Evaluasi
    coords_rad = np.radians(df[['Latitude', 'Longitude']].values)
    coords_raw = df[['Latitude', 'Longitude']].values

    print("\n" + "="*60)
    evaluasi_cluster(coords_rad, labels_hav, "DBSCAN Haversine")
    evaluasi_cluster(coords_raw, labels_euclid, "DBSCAN Euclidean")

    # Plot perbandingan
    plot_perbandingan(df, labels_hav, labels_euclid)

    # Profil cluster Haversine
    n_cluster_hav = len(set(labels_hav)) - (1 if -1 in labels_hav else 0)
    if n_cluster_hav > 0:
        print("\n=== PROFIL CLUSTER HAVERSINE ===")
        df_profil = df.copy()
        df_profil['Cluster'] = labels_hav
        profil = df_profil.groupby('Cluster').agg({
            'Latitude': 'mean',
            'Longitude': 'mean',
        }).round(4)
        profil['Jumlah'] = df_profil.groupby('Cluster').size()
        print(profil)

    # Simpan output
    simpan_hasil(df, labels_hav, args.output)
    print("\n✅ Selesai!")


if __name__ == "__main__":
    main()
