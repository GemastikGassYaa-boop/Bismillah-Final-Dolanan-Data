"""
quick_viz.py — Semua fungsi visualisasi dalam satu file.

Cara pakai:
    from quick_viz import (
        plot_elbow_silhouette,
        plot_cluster_profile,
        plot_radar_cluster,
        plot_pairplot_cluster,
        plot_cluster_heatmap,
        plot_pca_scatter,
        print_cluster_summary,
    )

    # Ganti X dan df sesuai data lomba, lalu panggil:
    plot_radar_cluster(df, cluster_col='cluster', feature_cols=FEATURE_COLS)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Setup global ──
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.dpi'     : 150,
    'font.size'      : 11,
    'axes.titlesize' : 13,
    'axes.labelsize' : 11,
    'legend.fontsize': 10,
})

# Warna default — konsisten di semua fungsi
WARNA_CLUSTER = {
    0: '#E74C3C',  # merah
    1: '#3498DB',  # biru
    2: '#2ECC71',  # hijau
    3: '#F39C12',  # oranye
    4: '#9B59B6',  # ungu
    5: '#1ABC9C',  # tosca
    6: '#E67E22',  # oranye tua
    7: '#8E44AD',  # ungu tua
}
WARNA_LIST = list(WARNA_CLUSTER.values())


# ════════════════════════════════════════════════════════════
# 1. ELBOW + SILHOUETTE — Penentuan K Optimal
# ════════════════════════════════════════════════════════════
def plot_elbow_silhouette(X, k_range=range(2, 11), random_state=42,
                          savefig=None, figsize=(13, 10)):
    """
    Plot 4 metrik K-Means (Elbow, Silhouette, CH, DB) dalam subplot 2×2.

    Parameter:
        X           : array data yang sudah di-scale
        k_range     : range k yang dicoba (default 2-10)
        random_state: seed untuk reproducibility
        savefig     : path untuk menyimpan (misal 'elbow.png'), None = tidak simpan
        figsize     : ukuran figure

    Return:
        fig, metrik_df (DataFrame semua metrik)
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                                 davies_bouldin_score)

    inertia, sil, ch, db = [], [], [], []
    k_list = list(k_range)

    for k in k_list:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, labels))
        ch.append(calinski_harabasz_score(X, labels))
        db.append(davies_bouldin_score(X, labels))

    metrik_df = pd.DataFrame({
        'k': k_list, 'Inertia': inertia,
        'Silhouette': sil, 'Calinski_Harabasz': ch, 'Davies_Bouldin': db
    })

    k_sil = k_list[sil.index(max(sil))]
    k_ch  = k_list[ch.index(max(ch))]
    k_db  = k_list[db.index(min(db))]

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    warna_g, warna_t = '#2C3E50', '#E74C3C'

    # Elbow
    axes[0,0].plot(k_list, inertia, 'o-', color=warna_g, linewidth=2, markersize=7)
    axes[0,0].axvline(k_sil, color=warna_t, linestyle='--', alpha=0.7)
    axes[0,0].set(xlabel='k', ylabel='Inertia',
                  title='① Elbow Method\n(cari titik siku)')
    axes[0,0].set_xticks(k_list)

    # Silhouette
    axes[0,1].plot(k_list, sil, 's-', color='#3498DB', linewidth=2, markersize=7)
    axes[0,1].scatter([k_sil], [max(sil)], color=warna_t, s=150, zorder=5)
    axes[0,1].set(xlabel='k', ylabel='Silhouette',
                  title=f'② Silhouette (↑ lebih baik)\nTerbaik: k={k_sil} ({max(sil):.3f})')
    axes[0,1].set_xticks(k_list)

    # Calinski-Harabasz
    axes[1,0].plot(k_list, ch, '^-', color='#2ECC71', linewidth=2, markersize=7)
    axes[1,0].scatter([k_ch], [max(ch)], color=warna_t, s=150, zorder=5)
    axes[1,0].set(xlabel='k', ylabel='Calinski-Harabasz',
                  title=f'③ Calinski-Harabasz (↑ lebih baik)\nTerbaik: k={k_ch}')
    axes[1,0].set_xticks(k_list)

    # Davies-Bouldin
    axes[1,1].plot(k_list, db, 'D-', color='#F39C12', linewidth=2, markersize=7)
    axes[1,1].scatter([k_db], [min(db)], color=warna_t, s=150, zorder=5)
    axes[1,1].set(xlabel='k', ylabel='Davies-Bouldin',
                  title=f'④ Davies-Bouldin (↓ lebih baik)\nTerbaik: k={k_db}')
    axes[1,1].set_xticks(k_list)

    suara = {}
    for kv in [k_sil, k_ch, k_db]:
        suara[kv] = suara.get(kv, 0) + 1
    k_rek = max(suara, key=suara.get)
    plt.suptitle(f'Penentuan K Optimal — ⭐ Rekomendasi: k={k_rek}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    if savefig:
        plt.savefig(savefig, dpi=200, bbox_inches='tight', facecolor='white')
    plt.show()
    return fig, metrik_df


# ════════════════════════════════════════════════════════════
# 2. CLUSTER PROFILING BAR
# ════════════════════════════════════════════════════════════
def plot_cluster_profile(df, cluster_col, feature_cols, nama_cluster=None,
                         savefig=None):
    """
    Grouped bar chart profil cluster (nilai asli + normalized).

    Parameter:
        df           : DataFrame
        cluster_col  : kolom cluster (int/str)
        feature_cols : list kolom fitur numerik
        nama_cluster : dict {id: nama_bisnis}
        savefig      : path simpan gambar

    Return:
        fig, profil (DataFrame rata-rata per cluster)
    """
    n_fitur = len(feature_cols)
    profil  = df.groupby(cluster_col)[feature_cols].mean()

    if nama_cluster:
        profil.index = [nama_cluster.get(k, f'C{k}') for k in profil.index]

    profil_norm = profil.copy()
    for kol in feature_cols:
        mn, mx = profil[kol].min(), profil[kol].max()
        profil_norm[kol] = (profil[kol] - mn) / (mx - mn + 1e-8)

    n_cluster = len(profil)
    fig, axes = plt.subplots(1, 2, figsize=(6 * max(n_fitur, 2), 6))
    x = np.arange(n_cluster)
    lebar = 0.8 / n_fitur

    for panel_idx, (ax, data, judul) in enumerate(zip(
        axes,
        [profil, profil_norm],
        ['Nilai Asli', 'Normalized (0–1)']
    )):
        for i, kol in enumerate(feature_cols):
            offset = (i - n_fitur / 2 + 0.5) * lebar
            bars = ax.bar(x + offset, data[kol].values, lebar * 0.9,
                          label=kol, alpha=0.85, edgecolor='white')
            if panel_idx == 0:  # anotasi hanya di panel kiri
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            h + data.values.max() * 0.01,
                            f'{h:.1f}', ha='center', va='bottom',
                            fontsize=8, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(profil.index, rotation=15, ha='right', fontsize=9)
        ax.set_title(f'Profil Cluster — {judul}')
        ax.legend(title='Fitur', fontsize=9)
        ymax = data.values.max()
        ax.set_ylim(0, ymax * 1.18 if panel_idx == 0 else 1.18)

    plt.suptitle('Cluster Profiling', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if savefig:
        plt.savefig(savefig, dpi=200, bbox_inches='tight', facecolor='white')
    plt.show()

    # Tabel ringkasan
    tabel = profil.copy().round(2)
    tabel.insert(0, 'Ukuran', df.groupby(cluster_col).size().values)
    tabel['% Total'] = (tabel['Ukuran'] / len(df) * 100).round(1)
    return fig, tabel


# ════════════════════════════════════════════════════════════
# 3. RADAR CHART
# ════════════════════════════════════════════════════════════
def plot_radar_cluster(df, cluster_col, feature_cols, nama_cluster=None,
                       mode='combined', savefig=None):
    """
    Radar/spider chart untuk profiling cluster.

    Parameter:
        mode : 'combined' (1 chart) atau 'subplot' (per cluster)
    """
    n_cluster = df[cluster_col].nunique()
    k_list    = sorted(df[cluster_col].unique())
    n_fitur   = len(feature_cols)

    profil = df.groupby(cluster_col)[feature_cols].mean()
    profil_norm = profil.copy()
    for kol in feature_cols:
        mn, mx = profil[kol].min(), profil[kol].max()
        profil_norm[kol] = (profil[kol] - mn) / (mx - mn + 1e-8)

    angles = np.linspace(0, 2 * np.pi, n_fitur, endpoint=False).tolist()
    angles += angles[:1]

    if mode == 'combined':
        fig, ax = plt.subplots(figsize=(9, 8), subplot_kw=dict(polar=True))
        for k in k_list:
            nilai = profil_norm.loc[k, feature_cols].tolist() + [profil_norm.loc[k, feature_cols[0]]]
            warna = WARNA_CLUSTER.get(k, '#95a5a6')
            nama  = nama_cluster.get(k, f'C{k}') if nama_cluster else f'Cluster {k}'
            ax.plot(angles, nilai, 'o-', linewidth=2.5, color=warna, label=nama)
            ax.fill(angles, nilai, alpha=0.15, color=warna)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(feature_cols, fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['25%','50%','75%','100%'], fontsize=8, color='gray')
        ax.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), title='Cluster')
        ax.set_title('Radar Chart — Profil Cluster\n(nilai normalized 0–1)',
                     fontsize=13, fontweight='bold', pad=20)
        plt.tight_layout()
    else:
        ncols = min(3, n_cluster)
        nrows = (n_cluster + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 5*nrows),
                                 subplot_kw=dict(polar=True))
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
        for idx, k in enumerate(k_list):
            ax = axes[idx]
            nilai = profil_norm.loc[k, feature_cols].tolist() + [profil_norm.loc[k, feature_cols[0]]]
            warna = WARNA_CLUSTER.get(k, '#95a5a6')
            nama  = nama_cluster.get(k, f'C{k}') if nama_cluster else f'C{k}'
            ax.plot(angles, nilai, 'o-', linewidth=2.5, color=warna)
            ax.fill(angles, nilai, alpha=0.3, color=warna)
            ax.set_xticks(angles[:-1]); ax.set_xticklabels(feature_cols, fontsize=9)
            ax.set_ylim(0, 1.05); ax.set_yticks([0.5, 1.0])
            ax.set_yticklabels(['50%','100%'], fontsize=7, color='gray')
            ukuran = (df[cluster_col] == k).sum()
            ax.set_title(f'{nama}\n(n={ukuran})', fontsize=11,
                         fontweight='bold', color=warna, pad=12)
        for idx in range(len(k_list), len(axes)):
            axes[idx].set_visible(False)
        plt.suptitle('Radar Chart — Profil Tiap Cluster', fontsize=14, fontweight='bold')
        plt.tight_layout()

    if savefig:
        plt.savefig(savefig, dpi=200, bbox_inches='tight', facecolor='white')
    plt.show()
    return fig


# ════════════════════════════════════════════════════════════
# 4. PAIRPLOT CLUSTER
# ════════════════════════════════════════════════════════════
def plot_pairplot_cluster(df, cluster_col, feature_cols, max_features=5,
                          diag_kind='kde', alpha=0.6, s=30):
    """
    Pairplot dengan hue per cluster. Otomatis batasi fitur jika > max_features.
    """
    if len(feature_cols) > max_features:
        feature_cols = df[feature_cols].var().sort_values(ascending=False).index[:max_features].tolist()
        print(f'ℹ️ Fitur dibatasi ke {max_features}: {feature_cols}')

    n_cluster = df[cluster_col].nunique()
    palette   = WARNA_LIST[:n_cluster]
    df = df.copy()
    col_str = '__cl__'
    df[col_str] = 'C' + df[cluster_col].astype(str)
    order = sorted(df[col_str].unique())

    g = sns.pairplot(
        df[feature_cols + [col_str]],
        hue=col_str, hue_order=order, palette=palette,
        diag_kind=diag_kind,
        plot_kws={'alpha': alpha, 's': s, 'edgecolor': 'none'},
        diag_kws={'alpha': 0.6, 'fill': True}
    )
    g.fig.suptitle('Pairplot — Relasi Fitur per Cluster', y=1.02,
                   fontsize=13, fontweight='bold')
    g.add_legend(title='Cluster', bbox_to_anchor=(1.05, 0.5), loc='center left')
    plt.tight_layout()
    plt.show()
    return g


# ════════════════════════════════════════════════════════════
# 5. HEATMAP CLUSTER
# ════════════════════════════════════════════════════════════
def plot_cluster_heatmap(df, cluster_col, feature_cols, nama_cluster=None,
                         normalize='zscore', cmap='RdYlGn', savefig=None):
    """
    Heatmap rata-rata fitur per cluster. Bagus untuk banyak fitur (>5).

    normalize: 'zscore', 'minmax', atau None
    """
    n_cluster = df[cluster_col].nunique()
    n_fitur   = len(feature_cols)
    profil    = df.groupby(cluster_col)[feature_cols].mean()

    ukuran = df.groupby(cluster_col).size()
    label_index = [
        f"{nama_cluster.get(k,'C'+str(k)) if nama_cluster else 'C'+str(k)} (n={ukuran[k]})"
        for k in sorted(df[cluster_col].unique())
    ]

    if normalize == 'zscore':
        data_w = profil.apply(lambda x: (x - x.mean()) / (x.std() + 1e-8), axis=0)
        center = 0
    elif normalize == 'minmax':
        data_w = profil.apply(lambda x: (x - x.min()) / (x.max() - x.min() + 1e-8), axis=0)
        center = 0.5
    else:
        data_w = profil
        center = None

    figsize = (max(8, n_fitur * 1.5), max(4, n_cluster * 1.2))
    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        data_w, ax=ax,
        annot=profil.round(1), fmt='.1f',
        cmap=cmap, center=center,
        linewidths=1.0, linecolor='white',
        annot_kws={'size': 11, 'weight': 'bold'},
        xticklabels=feature_cols,
        yticklabels=label_index
    )
    ax.set_title(f'Heatmap Profil Cluster ({normalize})', fontsize=13, fontweight='bold')
    ax.tick_params(axis='x', rotation=30)
    ax.tick_params(axis='y', rotation=0)
    plt.tight_layout()
    if savefig:
        plt.savefig(savefig, dpi=200, bbox_inches='tight', facecolor='white')
    plt.show()
    return fig, profil


# ════════════════════════════════════════════════════════════
# 6. PCA SCATTER
# ════════════════════════════════════════════════════════════
def plot_pca_scatter(X_scaled, labels, nama_cluster=None, savefig=None):
    """
    Scatter plot 2D hasil PCA dengan warna per cluster.
    Berguna untuk membuktikan cluster terpisah di ruang 2D.

    Parameter:
        X_scaled    : array data yang sudah di-scale
        labels      : array label cluster
        nama_cluster: dict {id: nama}
    """
    from sklearn.decomposition import PCA

    pca  = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)
    var  = pca.explained_variance_ratio_

    k_list    = sorted(set(labels))
    n_cluster = len([k for k in k_list if k != -1])

    fig, ax = plt.subplots(figsize=(9, 6))

    for k in k_list:
        mask  = labels == k
        warna = '#aaaaaa' if k == -1 else WARNA_CLUSTER.get(k, '#95a5a6')
        nama  = 'Noise' if k == -1 else (nama_cluster.get(k, f'Cluster {k}') if nama_cluster else f'Cluster {k}')
        marker = 'x' if k == -1 else 'o'
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=warna, label=nama, s=60 if k != -1 else 20,
                   alpha=0.8 if k != -1 else 0.4,
                   edgecolors='white' if k != -1 else 'none',
                   linewidth=0.5, marker=marker)

    ax.set_xlabel(f'PC1 ({var[0]*100:.1f}%)', fontsize=11)
    ax.set_ylabel(f'PC2 ({var[1]*100:.1f}%)', fontsize=11)
    ax.set_title(f'PCA Scatter — Separasi Cluster\n'
                 f'Explained variance: {(var[0]+var[1])*100:.1f}%', fontsize=13, fontweight='bold')
    ax.legend(title='Cluster', framealpha=0.9)
    plt.tight_layout()
    if savefig:
        plt.savefig(savefig, dpi=200, bbox_inches='tight', facecolor='white')
    plt.show()
    return fig


# ════════════════════════════════════════════════════════════
# 7. PRINT CLUSTER SUMMARY — Tabel teks untuk reporting cepat
# ════════════════════════════════════════════════════════════
def print_cluster_summary(df, cluster_col, feature_cols, nama_cluster=None):
    """
    Print tabel ringkasan cluster ke konsol.
    Berguna untuk logging cepat saat lomba.
    """
    from sklearn.metrics import silhouette_score

    profil = df.groupby(cluster_col)[feature_cols].agg(['mean', 'std']).round(2)
    ukuran = df.groupby(cluster_col).size()

    print('=' * 70)
    print('RINGKASAN CLUSTER')
    print('=' * 70)
    for k in sorted(df[cluster_col].unique()):
        nama = nama_cluster.get(k, f'Cluster {k}') if nama_cluster else f'Cluster {k}'
        n    = ukuran[k]
        pct  = n / len(df) * 100
        print(f'\n[{nama}] — {n} anggota ({pct:.1f}%)')
        for kol in feature_cols:
            mu  = profil.loc[k, (kol, 'mean')]
            std = profil.loc[k, (kol, 'std')]
            print(f'   {kol:20s}: {mu:8.2f} ± {std:.2f}')
    print('\n' + '=' * 70)
