# 🎨 VISUALISASI TOOLKIT — Panduan Kompetisi Clustering

Template visualisasi siap pakai: ganti nama dataframe dan kolom → langsung jalan.

---

## Kapan Pakai Visualisasi Apa?

| Situasi | Visualisasi | File |
|---------|-------------|------|
| Menentukan jumlah cluster optimal | Elbow + Silhouette + CH + DB (2×2) | `04_clustering_specific/01_elbow_silhouette.ipynb` |
| Membandingkan karakteristik cluster (≤5 fitur) | **Radar Chart** ← paling WOW | `04_clustering_specific/04_radar_chart.ipynb` |
| Membandingkan karakteristik cluster (>5 fitur) | Heatmap cluster mean | `04_clustering_specific/05_heatmap_cluster.ipynb` |
| Lihat distribusi fitur per cluster | Violin plot / Boxplot per cluster | `02_seaborn_statistical/notebook.ipynb` |
| Membuktikan cluster terpisah di ruang 2D | PCA Scatter dengan hue=cluster | `02_seaborn_statistical/notebook.ipynb` |
| Lihat relasi antar fitur per cluster | Pairplot | `04_clustering_specific/03_pairplot_cluster.ipynb` |
| Presentasi ke juri (semua visualisasi) | Full Report Template | `05_template_siap_pakai/template_full_report.ipynb` |
| Cepat panggil 1 fungsi saja | quick_viz.py (import fungsi) | `05_template_siap_pakai/quick_viz.py` |
| Profiling cluster dengan bar chart | Grouped bar + tabel ringkasan | `04_clustering_specific/02_cluster_profiling_bar.ipynb` |
| Presentasi interaktif / demo live | Plotly scatter + parallel coords | `03_plotly_interactive/notebook.ipynb` |
| Data ada Lat/Long | Folium map | `../SPASIAL_CLUSTERING/03_visualisasi_peta/notebook.ipynb` |
| Laporan statis (PDF/PNG export) | Matplotlib essentials | `01_matplotlib_essentials/notebook.ipynb` |

---

## Urutan Kerja Saat Lomba

```
1. Selesai clustering → punya df dengan kolom 'cluster'
2. Buka template_full_report.ipynb
3. Isi bagian KONFIGURASI (5 menit):
   - FILE_PATH, FEATURE_COLS, CLUSTER_COL, N_CLUSTERS
   - WARNA_CLUSTER (sudah ada default)
4. Run All → semua visualisasi keluar otomatis
5. Ganti NAMA_CLUSTER setelah lihat profiling
6. Screenshot / export untuk presentasi
```

---

## Warna Cluster Standar (Konsisten di Semua File)

```python
WARNA_CLUSTER = {
    0: '#E74C3C',  # merah
    1: '#3498DB',  # biru
    2: '#2ECC71',  # hijau
    3: '#F39C12',  # oranye
    4: '#9B59B6',  # ungu
}
# Sebagai list untuk cmap/palette:
WARNA_LIST = list(WARNA_CLUSTER.values())
```

---

## Style Default

```python
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})
```

---

## Isi Folder

| Folder | Fokus |
|--------|-------|
| `01_matplotlib_essentials/` | Layout, anotasi, savefig, style — dasar yang sering terlewat |
| `02_seaborn_statistical/` | Pairplot, violin, KDE overlay, heatmap korelasi cantik |
| `03_plotly_interactive/` | Scatter interaktif, 3D, parallel coords, sunburst |
| `04_clustering_specific/` | 5 template khusus clustering: elbow, profiling, pairplot, radar, heatmap |
| `05_template_siap_pakai/` | `template_full_report.ipynb` + `quick_viz.py` (semua fungsi) |
