"""
nlp_utils.py — Fungsi NLP siap pakai untuk kompetisi Dolanan Data NEXUS 2026

Cara pakai:
    import sys; sys.path.append('../05_template_siap_pakai')
    from nlp_utils import preprocess_text, vectorize_tfidf, ...

Library yang dibutuhkan:
    pip install nltk PySastrawi wordcloud textblob
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.dpi': 150, 'font.size': 11})

WARNA_CLUSTER = {0:'#E74C3C', 1:'#3498DB', 2:'#2ECC71', 3:'#F39C12', 4:'#9B59B6'}
WARNA_LIST    = list(WARNA_CLUSTER.values())

# ============================================================
def preprocess_text(text, lang='id', remove_numbers=True,
                    custom_stopwords=None, pakai_stemming=True):
    """
    Preprocessing lengkap: clean → tokenize → stopword → stem.

    ⭐ TUNING:
        lang              — 'id' (Indonesia) atau 'en' (English)
        remove_numbers    — True = hapus angka, False = pertahankan
        custom_stopwords  — list kata tambahan yang dihapus
        pakai_stemming    — True = stem kata, False = skip

    Return: string teks bersih
    """
    import nltk
    for resource in ['stopwords', 'punkt', 'punkt_tab']:
        try:
            nltk.data.find(f'tokenizers/{resource}')
        except LookupError:
            nltk.download(resource, quiet=True)

    from nltk.corpus import stopwords as nltk_sw
    from nltk.stem import PorterStemmer

    if not isinstance(text, str) or not text.strip():
        return ''

    # Step 1: Cleaning
    text = re.sub(r'<[^>]+>', ' ', text)           # hapus HTML
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)  # hapus URL
    text = re.sub(r'@\w+|#\w+', ' ', text)         # hapus mention/hashtag
    if remove_numbers:
        text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text, flags=re.UNICODE)
    text = text.encode('ascii', 'ignore').decode('ascii')

    # Step 2: Normalisasi
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()

    # Step 3: Tokenisasi
    tokens = text.split()

    # Step 4: Stopword removal
    sw = set()
    try:
        sw.update(nltk_sw.words('english'))
    except Exception:
        pass
    if lang == 'id':
        try:
            sw.update(nltk_sw.words('indonesian'))
        except Exception:
            pass
        # Stopword Indonesia umum
        sw.update(['yang', 'dan', 'di', 'ke', 'dari', 'ini', 'itu', 'dengan',
                   'untuk', 'ada', 'adalah', 'atau', 'tapi', 'juga', 'sudah',
                   'tidak', 'bisa', 'saya', 'aku', 'kamu', 'kami', 'mereka'])

    if custom_stopwords:
        sw.update(custom_stopwords)

    tokens = [t for t in tokens if t not in sw and len(t) >= 2]

    # Step 5: Stemming
    if pakai_stemming:
        try:
            from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
            stemmer = StemmerFactory().create_stemmer()
            if lang == 'id':
                tokens = [stemmer.stem(t) for t in tokens]
            else:
                ps = PorterStemmer()
                tokens = [ps.stem(t) for t in tokens]
        except ImportError:
            ps = PorterStemmer()
            tokens = [ps.stem(t) for t in tokens]

    return ' '.join(tokens)


# ============================================================
def vectorize_tfidf(texts, max_features=1000, ngram_range=(1, 2),
                    min_df=2, max_df=0.90, sublinear_tf=True):
    """
    TF-IDF vectorization dengan parameter optimal.

    ⭐ TUNING:
        max_features — jumlah kata maksimal (vocabulary size)
        ngram_range  — (1,1) unigram saja, (1,2) tambah bigram
        min_df       — kata harus muncul minimal N dokumen
        max_df       — buang kata yang ada di > N% dokumen

    Return:
        X_tfidf     : sparse matrix (n_docs × max_features)
        vectorizer  : TfidfVectorizer yang sudah di-fit
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(
        max_features = max_features,
        ngram_range  = ngram_range,
        min_df       = min_df,
        max_df       = max_df,
        sublinear_tf = sublinear_tf,
    )
    X_tfidf = vectorizer.fit_transform(texts)

    print(f'✅ TF-IDF: {len(texts)} dokumen × {X_tfidf.shape[1]} fitur')
    print(f'   Sparsity: {(1 - X_tfidf.nnz / (X_tfidf.shape[0]*X_tfidf.shape[1]))*100:.1f}% kosong')

    return X_tfidf, vectorizer


# ============================================================
def reduce_dimensions(X_tfidf, n_components=50, normalize_output=True, random_state=42):
    """
    TruncatedSVD untuk sparse matrix teks.

    ⚠️ PERHATIKAN: Gunakan TruncatedSVD (bukan PCA) untuk sparse matrix!

    ⭐ TUNING:
        n_components     — 30-100 umumnya cukup
        normalize_output — True = L2 normalization (disarankan untuk K-Means)

    Return:
        X_svd : dense array (n_docs × n_components)
        svd   : TruncatedSVD yang sudah di-fit
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    X_svd = svd.fit_transform(X_tfidf)

    if normalize_output:
        X_svd = normalize(X_svd, norm='l2')

    var_pct = svd.explained_variance_ratio_.sum() * 100
    print(f'✅ TruncatedSVD: {X_tfidf.shape[1]}D → {n_components}D ({var_pct:.1f}% variance)')

    return X_svd, svd


# ============================================================
def get_top_keywords(X_tfidf, vectorizer, cluster_labels, n_words=10):
    """
    Ambil top N kata per cluster berdasarkan rata-rata TF-IDF.

    Return:
        top_kw : dict {cluster_id: [(kata, skor), ...]}
    """
    feature_names = vectorizer.get_feature_names_out()
    top_kw = {}

    for k in sorted(set(cluster_labels)):
        mask   = cluster_labels == k
        X_grp  = X_tfidf[mask]
        mean_v = X_grp.mean(axis=0)
        if hasattr(mean_v, 'A1'):
            mean_v = mean_v.A1
        else:
            mean_v = np.asarray(mean_v).flatten()

        top_idx = np.argsort(mean_v)[::-1][:n_words]
        top_kw[k] = [(feature_names[i], float(mean_v[i])) for i in top_idx]

    return top_kw


# ============================================================
def plot_wordcloud_clusters(texts, cluster_labels, n_clusters,
                            nama_cluster=None, figsize=None):
    """
    WordCloud per cluster dengan colormap berbeda.

    ⭐ TUNING:
        texts         — list teks (sudah dipreprocess)
        cluster_labels— array label cluster
        nama_cluster  — dict {id: nama} untuk judul

    Return:
        fig
    """
    try:
        from wordcloud import WordCloud
    except ImportError:
        print('⚠️ WordCloud tidak tersedia. Install: pip install wordcloud')
        return None

    COLORMAPS = ['Reds', 'Blues', 'Greens', 'Oranges', 'Purples']

    ncols = min(2, n_clusters)
    nrows = (n_clusters + ncols - 1) // ncols
    if figsize is None:
        figsize = (8 * ncols, 5 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for k in range(n_clusters):
        mask  = np.array(cluster_labels) == k
        teks  = ' '.join([t for t, m in zip(texts, mask) if m])

        if not teks.strip():
            axes[k].set_visible(False)
            continue

        wc = WordCloud(
            width=500, height=350,
            background_color='white',
            colormap=COLORMAPS[k % len(COLORMAPS)],
            max_words=50,
            collocations=False,
        ).generate(teks)

        n_cl = int(mask.sum())
        nama = nama_cluster.get(k, f'Cluster {k}') if nama_cluster else f'Cluster {k}'
        axes[k].imshow(wc, interpolation='bilinear')
        axes[k].axis('off')
        axes[k].set_title(f'{nama} (n={n_cl})', fontsize=11, fontweight='bold',
                          color=WARNA_CLUSTER.get(k, 'black'))

    for i in range(n_clusters, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle('WordCloud per Cluster', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()

    return fig


# ============================================================
def plot_cluster_keywords_bar(top_keywords_dict, nama_cluster=None, figsize=None):
    """
    Bar chart horizontal top keywords per cluster.

    ⭐ TUNING:
        top_keywords_dict — output dari get_top_keywords()
        nama_cluster      — dict {id: nama} untuk judul

    Return:
        fig
    """
    n_clusters = len(top_keywords_dict)
    ncols = min(2, n_clusters)
    nrows = (n_clusters + ncols - 1) // ncols
    if figsize is None:
        figsize = (9 * ncols, 5 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for k, kws in top_keywords_dict.items():
        kata  = [w for w, _ in kws]
        skor  = [s for _, s in kws]
        ax    = axes[k]
        warna = WARNA_CLUSTER.get(k, '#95a5a6')
        ax.barh(kata[::-1], skor[::-1], color=warna, edgecolor='white')
        nama = nama_cluster.get(k, f'Cluster {k}') if nama_cluster else f'Cluster {k}'
        ax.set_title(f'Top Keywords — {nama}', fontsize=11, fontweight='bold', color=warna)
        ax.set_xlabel('TF-IDF Score (rata-rata cluster)')

    for i in range(n_clusters, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle('Top Keywords per Cluster (TF-IDF)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.show()

    return fig


# ============================================================
def full_nlp_pipeline(df, text_col, n_clusters=3, lang='id',
                      max_features=1000, n_svd=50, random_state=42,
                      custom_stopwords=None):
    """
    Pipeline lengkap NLP clustering dalam satu fungsi.
    Cocok untuk lomba saat waktu terbatas!

    ⭐ TUNING:
        text_col         — nama kolom teks
        n_clusters       — jumlah cluster K-Means
        lang             — 'id' atau 'en'
        max_features     — vocabulary TF-IDF
        n_svd            — dimensi setelah TruncatedSVD
        custom_stopwords — list stopword tambahan

    Return:
        df dengan kolom 'cluster' ditambahkan
        top_keywords dict
        silhouette score
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    print('=== FULL NLP PIPELINE ===')

    # Step 1: Preprocessing
    print('Step 1: Preprocessing...')
    texts_clean = df[text_col].fillna('').apply(
        lambda t: preprocess_text(t, lang=lang, custom_stopwords=custom_stopwords)
    ).tolist()

    # Step 2: TF-IDF
    print('Step 2: TF-IDF vectorization...')
    X_tfidf, vectorizer = vectorize_tfidf(texts_clean, max_features=max_features)

    # Step 3: TruncatedSVD
    print('Step 3: TruncatedSVD...')
    X_svd, svd = reduce_dimensions(X_tfidf, n_components=n_svd, random_state=random_state)

    # Step 4: K-Means
    print('Step 4: K-Means clustering...')
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X_svd)
    df = df.copy()
    df['cluster'] = labels

    sil = silhouette_score(X_svd, labels)
    print(f'Silhouette Score: {sil:.4f}')

    # Step 5: Top keywords
    top_kw = get_top_keywords(X_tfidf, vectorizer, labels)
    print('\nTop 5 keywords per cluster:')
    for k, kws in top_kw.items():
        top5 = ', '.join([w for w, _ in kws[:5]])
        n_cl = (labels == k).sum()
        print(f'  Cluster {k} (n={n_cl}): {top5}')

    return df, top_kw, sil
