"""
pca_utils.py — Fungsi PCA siap pakai untuk kompetisi Dolanan Data NEXUS 2026

Cara pakai:
    import sys; sys.path.append('../04_template_siap_pakai')
    from pca_utils import fit_pca_auto, plot_explained_variance, plot_pca_scatter, ...
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# Warna konsisten untuk cluster
WARNA_CLUSTER = {0:'#E74C3C', 1:'#3498DB', 2:'#2ECC71', 3:'#F39C12', 4:'#9B59B6'}
WARNA_LIST    = list(WARNA_CLUSTER.values())

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.dpi': 150, 'font.size': 11})


# ============================================================
def fit_pca_auto(X_scaled, variance_threshold=0.90, random_state=42, verbose=True):
    """
    Fit PCA dengan n_components otomatis berdasarkan variance threshold.

    ⭐ TUNING:
        variance_threshold — 0.80 (hemat) / 0.90 (standar) / 0.95 (konservatif)

    Return:
        pca      : PCA object yang sudah di-fit (n_components optimal)
        X_pca    : data setelah transformasi PCA
        n_opt    : jumlah komponen yang dipilih
    """
    from sklearn.decomposition import PCA

    # Fit PCA penuh dulu untuk cek variance
    pca_full = PCA(random_state=random_state)
    pca_full.fit(X_scaled)
    ev_cum = np.cumsum(pca_full.explained_variance_ratio_)

    # Pilih n_components
    n_opt = int(np.argmax(ev_cum >= variance_threshold) + 1)

    # Fit ulang dengan n_opt
    pca = PCA(n_components=n_opt, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)

    if verbose:
        var_actual = pca.explained_variance_ratio_.sum() * 100
        print(f'✅ PCA Auto-fit:')
        print(f'   Threshold      : {variance_threshold:.0%}')
        print(f'   n_components   : {n_opt} (dari {X_scaled.shape[1]} fitur)')
        print(f'   Variance       : {var_actual:.2f}%')
        print(f'   Reduksi        : {X_scaled.shape[1]}D → {n_opt}D')

    return pca, X_pca, n_opt


# ============================================================
def plot_explained_variance(pca_or_X_scaled, threshold=0.90,
                            figsize=(12, 5), title_prefix='', random_state=42):
    """
    Plot scree + kumulatif explained variance.

    ⭐ TUNING:
        pca_or_X_scaled — bisa PCA object (sudah fit) atau X_scaled (akan di-fit)
        threshold       — garis threshold yang ditampilkan

    Return:
        fig, n_opt
    """
    from sklearn.decomposition import PCA

    # Terima PCA object atau data mentah
    if hasattr(pca_or_X_scaled, 'explained_variance_ratio_'):
        ev = pca_or_X_scaled.explained_variance_ratio_
    else:
        pca_full = PCA(random_state=random_state)
        pca_full.fit(pca_or_X_scaled)
        ev = pca_full.explained_variance_ratio_

    ev_cum = np.cumsum(ev)
    n_opt  = int(np.argmax(ev_cum >= threshold) + 1)
    n_total = len(ev)
    komponen = [f'PC{i+1}' for i in range(n_total)]

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Kiri: per komponen (scree bar)
    warna_bar = ['#E74C3C' if i < n_opt else '#BDC3C7' for i in range(n_total)]
    axes[0].bar(range(1, n_total+1), ev * 100, color=warna_bar, edgecolor='white')
    axes[0].axvline(n_opt + 0.5, color='orange', linewidth=2, linestyle='--',
                    label=f'{threshold:.0%} threshold → n={n_opt}')
    axes[0].set_title('Scree Plot — Variance per Komponen', fontsize=11)
    axes[0].set_xlabel('PC ke-')
    axes[0].set_ylabel('Variance (%)')
    axes[0].legend(fontsize=9)

    # Kanan: kumulatif
    axes[1].fill_between(range(1, n_total+1), ev_cum * 100, alpha=0.25, color='#3498DB')
    axes[1].plot(range(1, n_total+1), ev_cum * 100, 'bo-', linewidth=2, markersize=7)
    axes[1].axhline(threshold * 100, color='orange', linestyle='--', linewidth=2,
                    label=f'{threshold:.0%} threshold')
    axes[1].axvline(n_opt, color='red', linestyle=':', linewidth=2,
                    label=f'n_opt = {n_opt}')
    axes[1].annotate(f'{ev_cum[n_opt-1]*100:.1f}%', (n_opt, ev_cum[n_opt-1]*100),
                     textcoords='offset points', xytext=(8, -12),
                     fontsize=10, fontweight='bold', color='red')
    axes[1].set_title('Kumulatif Explained Variance', fontsize=11)
    axes[1].set_xlabel('Jumlah Komponen')
    axes[1].set_ylabel('Variance (%)')
    axes[1].legend(fontsize=9)

    suptitle = f'Explained Variance PCA'
    if title_prefix:
        suptitle = f'{title_prefix} — {suptitle}'
    plt.suptitle(suptitle, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()

    return fig, n_opt


# ============================================================
def plot_pca_scatter(X_pca, labels, nama_cluster=None,
                     var_ratio=None, title='PCA Scatter', figsize=(8, 6),
                     alpha=0.7, s=50, savefig=None):
    """
    Scatter 2D hasil PCA dengan warna per cluster.

    ⭐ TUNING:
        X_pca        — array (n, 2) dari PCA n_components=2
        labels       — array label cluster
        nama_cluster — dict {id: nama} untuk legenda
        var_ratio    — explained_variance_ratio_ dari PCA viz (opsional, untuk label sumbu)

    Return:
        fig
    """
    fig, ax = plt.subplots(figsize=figsize)

    k_list = sorted(set(labels))
    for k in k_list:
        mask  = labels == k
        warna = WARNA_CLUSTER.get(k, '#95a5a6')
        nama  = nama_cluster.get(k, f'Cluster {k}') if nama_cluster else f'Cluster {k}'
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=warna, label=nama, alpha=alpha, s=s, edgecolors='none')

    # Label sumbu dengan variance jika tersedia
    if var_ratio is not None and len(var_ratio) >= 2:
        ax.set_xlabel(f'PC1 ({var_ratio[0]*100:.1f}%)', fontsize=11)
        ax.set_ylabel(f'PC2 ({var_ratio[1]*100:.1f}%)', fontsize=11)
    else:
        ax.set_xlabel('PC1', fontsize=11)
        ax.set_ylabel('PC2', fontsize=11)

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    plt.tight_layout()

    if savefig:
        fig.savefig(savefig, dpi=300, bbox_inches='tight', facecolor='white')
        print(f'✅ Disimpan: {savefig}')

    plt.show()
    return fig


# ============================================================
def plot_loadings(pca, feature_names, n_pc=2, top_n=10, figsize=None):
    """
    Loadings plot — kontribusi tiap fitur ke PC1 dan PC2.

    ⭐ TUNING:
        n_pc     — berapa PC yang ditampilkan (2 atau 3)
        top_n    — hanya tampilkan top N fitur terpenting

    Return:
        fig, df_loadings
    """
    loadings = pca.components_  # shape: (n_components, n_features)
    n_pc = min(n_pc, loadings.shape[0])

    # Ambil top fitur berdasarkan loading absolut tertinggi di PC manapun
    abs_max = np.abs(loadings[:n_pc]).max(axis=0)
    top_idx = np.argsort(abs_max)[::-1][:top_n]
    top_feat = [feature_names[i] for i in top_idx]

    df_loadings = pd.DataFrame(
        loadings[:n_pc, top_idx],
        index=[f'PC{i+1}' for i in range(n_pc)],
        columns=top_feat
    ).round(3)

    if figsize is None:
        figsize = (7 * n_pc, max(5, top_n * 0.5 + 2))

    fig, axes = plt.subplots(1, n_pc, figsize=figsize)
    if n_pc == 1:
        axes = [axes]

    for pc_idx, ax in enumerate(axes):
        vals  = [loadings[pc_idx, i] for i in top_idx]
        warna = ['#E74C3C' if v > 0 else '#3498DB' for v in vals]
        bars  = ax.barh(top_feat, vals, color=warna, edgecolor='white')
        ax.axvline(0, color='black', linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(val + (0.01 if val >= 0 else -0.01),
                    bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', va='center',
                    ha='left' if val >= 0 else 'right',
                    fontsize=8, fontweight='bold')
        ev_pct = pca.explained_variance_ratio_[pc_idx] * 100 if pc_idx < len(pca.explained_variance_ratio_) else 0
        ax.set_title(f'PC{pc_idx+1} Loadings ({ev_pct:.1f}% variance)\nMerah=positif, Biru=negatif',
                     fontsize=10)
        ax.set_xlabel('Loading value')

    plt.suptitle('Loadings Plot — Kontribusi Fitur ke Principal Components',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.show()

    print('Tabel loadings:')
    display(df_loadings)

    return fig, df_loadings


# ============================================================
def pca_summary(pca, feature_names, n_top=3):
    """
    Print tabel ringkasan: komponen, variance, dan top fitur kontributor.

    Return:
        df_summary
    """
    loadings = pca.components_
    ev       = pca.explained_variance_ratio_
    ev_cum   = np.cumsum(ev)

    rows = []
    for i, (ev_i, cum_i) in enumerate(zip(ev, ev_cum)):
        top_idx  = np.argsort(np.abs(loadings[i]))[::-1][:n_top]
        top_feat = ', '.join([
            f'{feature_names[j]}({loadings[i,j]:+.2f})'
            for j in top_idx
        ])
        rows.append({
            'Komponen'       : f'PC{i+1}',
            'Variance (%)'   : round(ev_i * 100, 2),
            'Kumulatif (%)'  : round(cum_i * 100, 2),
            f'Top {n_top} Fitur' : top_feat,
        })

    df_summary = pd.DataFrame(rows)
    print('=== RINGKASAN PCA ===')
    print(f'Input: {loadings.shape[1]} fitur → {loadings.shape[0]} komponen')
    display(df_summary)
    return df_summary
