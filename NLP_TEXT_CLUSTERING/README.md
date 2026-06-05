# 📝 NLP TEXT CLUSTERING — Panduan Lengkap Segmentasi Teks

## Kapan Dataset Teks Muncul di Kompetisi?

Dataset teks biasanya muncul dalam bentuk:
- **Review pelanggan** — feedback produk/layanan (rating + teks ulasan)
- **Feedback karyawan** — survei engagement/kepuasan
- **Tiket support** — keluhan atau pertanyaan customer service
- **Komentar media sosial** — opini publik tentang brand/produk
- **Deskripsi produk** — kategorisasi otomatis

---

## Pipeline Lengkap: Teks → Cluster

```
Teks Mentah
    ↓
1. PREPROCESSING (cleaning, normalisasi, tokenisasi, stopword, stemming)
    ↓
2. VECTORISASI (TF-IDF / Word2Vec / BERT)
    ↓
3. REDUKSI DIMENSI (TruncatedSVD — khusus sparse matrix)
    ↓
4. CLUSTERING (K-Means / DBSCAN / Agglomerative)
    ↓
5. INTERPRETASI (top keywords, WordCloud, bar chart)
    ↓
6. LABELING BISNIS (beri nama tiap cluster)
```

---

## Perbandingan Metode Vectorisasi

| Metode | Cara Kerja | Kelebihan | Kekurangan | Kapan Pakai |
|--------|------------|-----------|------------|-------------|
| **TF-IDF** | Frekuensi kata × keunikan | Cepat, interpretatif | Tidak menangkap makna | ✅ Default lomba |
| **Word2Vec** | Representasi semantik | Tangkap sinonim | Butuh corpus besar | Dataset besar |
| **BERT** | Deep learning | Paling akurat | Sangat lambat | Jika ada waktu |

---

## Tips Kompetisi: TF-IDF + K-Means adalah Kombinasi Paling Aman

```python
# Pipeline paling cepat dan reliable untuk lomba:
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans

tfidf   = TfidfVectorizer(max_features=1000, ngram_range=(1,2))
X_tfidf = tfidf.fit_transform(texts_clean)   # sparse matrix

svd     = TruncatedSVD(n_components=50, random_state=42)
X_svd   = svd.fit_transform(X_tfidf)         # dense, siap cluster

labels  = KMeans(n_clusters=3, random_state=42).fit_predict(X_svd)
```

---

## ⚠️ Peringatan: Clustering Teks Lebih Sulit dari Tabular

1. **Interpretasi sulit** — tidak ada angka nyata, hanya distribusi kata
2. **Silhouette rendah** — teks naturally overlapping, skor 0.1-0.3 bisa sudah bagus
3. **Preprocessing sangat berpengaruh** — kata yang tidak dibersihkan bisa mendominasi
4. **Bahasa campuran** — Indonesia + English perlu penanganan ganda
5. **Dimensi tinggi** — 1000+ fitur TF-IDF, WAJIB TruncatedSVD

---

## Decision Tree: Pilih Metode

```
Ukuran dataset teks?
├── < 1000 dokumen
│   └── TF-IDF + K-Means langsung (tanpa SVD jika fitur < 500)
│
├── 1000 – 50.000 dokumen
│   └── TF-IDF (max_features=1000-5000) + TruncatedSVD(50-100) + K-Means
│
└── > 50.000 dokumen
    └── TF-IDF + TruncatedSVD(100-200) + MiniBatchKMeans

Perlu tangkap semantik/sinonim?
└── YA → Word2Vec (gensim) → rata-rata vektor → clustering
```

---

## Isi Folder Ini

| Folder | Isi | Waktu Estimasi |
|--------|-----|----------------|
| `dataset/` | `generate_data.py` — 2 dataset simulasi | 5 menit |
| `01_text_preprocessing/` | Pipeline cleaning lengkap + fungsi reusable | 30 menit |
| `02_vectorisasi/` | TF-IDF vs Word2Vec + perbandingan | 30 menit |
| `03_clustering_teks/` | TruncatedSVD + K-Means + top keywords + WordCloud | 30 menit |
| `04_analisis_sentimen_cluster/` | Sentimen + clustering (TextBlob/VADER) | 30 menit |
| `05_template_siap_pakai/` | Template lomba + `nlp_utils.py` importable | 10 menit |

---

## Quick Reference — Install Library

```bash
pip install nltk PySastrawi wordcloud textblob gensim
python -m nltk.downloader stopwords punkt averaged_perceptron_tagger wordnet
```
