"""
generate_data.py — Buat 2 dataset teks simulasi realistis

Dataset 1: Review Pelanggan (500 baris) — e-commerce Indonesia
Dataset 2: Feedback Karyawan (300 baris) — survei engagement

Jalankan:
    python generate_data.py

Output:
    review_pelanggan.csv
    feedback_karyawan.csv
"""

import numpy as np
import pandas as pd
import random
import os

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# ============================================================
# DATASET 1: REVIEW PELANGGAN (500 baris)
# Cluster pola: Puas / Kecewa / Netral / Pertanyaan
# ============================================================

# Komponen kalimat per cluster
FRAGMEN_PUAS = {
    'pembuka': [
        'Produk ini', 'Barang yang saya beli', 'Item ini', 'Produk bagus,',
        'Sangat puas dengan', 'Keren banget!', 'Great product,',
        'Recommended banget,', 'Worth it banget,',
    ],
    'kualitas': [
        'kualitasnya sangat bagus', 'kualitas premium', 'materialnya oke',
        'bahan bagus dan kuat', 'build quality mantap', 'quality-nya top',
        'bahannya awet', 'finishing rapi', 'kualitas sesuai ekspektasi',
    ],
    'pengiriman': [
        'pengiriman cepat', 'dikirim tepat waktu', 'packaging aman',
        'packing rapi dan aman', 'cepet banget nyampenya', 'fast delivery',
        'sampai dengan selamat', 'pengiriman kilat', 'tiba sesuai estimasi',
    ],
    'rekomendasi': [
        'highly recommended!', 'wajib beli!', 'pasti beli lagi',
        'rekomendasiin ke teman', 'will buy again', 'five stars!',
        'produk terbaik yang pernah saya beli', 'tidak menyesal beli di sini',
        'recommended untuk semua!',
    ],
}

FRAGMEN_KECEWA = {
    'pembuka': [
        'Kecewa banget dengan', 'Sangat tidak puas dengan', 'Produk ini',
        'Barang yang datang', 'Sungguh mengecewakan,', 'Bohong!',
        'Tidak sesuai deskripsi,', 'Rugi beli produk ini,',
    ],
    'masalah': [
        'barang rusak saat datang', 'tidak sesuai foto', 'kualitas sangat buruk',
        'produk palsu', 'cacat dan lecet', 'warna berbeda jauh',
        'ukuran tidak pas', 'sudah minta refund tapi tidak direspon',
        'bahan murahan', 'tidak seperti yang dijanjikan',
    ],
    'pengiriman': [
        'pengiriman lambat banget', 'telat 2 minggu', 'packaging hancur',
        'barang tidak dikemas dengan baik', 'dikirim tanpa bubble wrap',
        'kurir tidak amanah', 'barang hilang di jalan',
    ],
    'penutup': [
        'Tidak akan beli lagi!', 'Minta refund!', 'Tolong ditingkatkan!',
        'Sangat tidak recommended.', 'One star!', 'Jangan beli di sini!',
        'Penipu!', 'Lapor ke CS tapi tidak ada respon.',
    ],
}

FRAGMEN_NETRAL = {
    'pembuka': [
        'Produk lumayan', 'Standar aja sih', 'Biasa saja,', 'Overall',
        'Cukup oke', 'Not bad', 'Boleh lah',
    ],
    'kualitas': [
        'kualitas standar untuk harga segini', 'sesuai harga',
        'tidak terlalu bagus tidak terlalu buruk', 'lumayan bisa dipakai',
        'worth it untuk harga murah', 'kualitas biasa saja',
        'cukup memuaskan', 'sesuai ekspektasi untuk produk budget',
    ],
    'catatan': [
        'tapi ada beberapa kekurangan', 'sayangnya warna sedikit berbeda',
        'pengiriman agak lama', 'bisa lebih baik lagi',
        'masih bisa ditingkatkan', 'harap seller lebih responsif',
    ],
}

FRAGMEN_TANYA = {
    'kalimat': [
        'Apakah produk ini tersedia untuk warna lain?',
        'Berapa lama garansinya?',
        'Apakah bisa dikirim ke luar kota?',
        'Ukuran L apakah masih tersedia?',
        'Bisa request custom warna tidak?',
        'Apakah produk ini original?',
        'Berapa estimasi pengiriman ke Surabaya?',
        'Produk ini cocok untuk anak usia 5 tahun?',
        'Ada diskon untuk pembelian lebih dari 5 pcs?',
        'Apakah bisa COD?',
        'Bahan materialnya apa ya?',
        'Garansi berlaku jika produk rusak dalam 1 minggu?',
    ],
}

KATEGORI_PRODUK = ['Elektronik', 'Fashion', 'Makanan', 'Skincare', 'Peralatan Rumah', 'Buku', 'Mainan']


def buat_kalimat_puas():
    p = FRAGMEN_PUAS
    kalimat = ' '.join([
        random.choice(p['pembuka']),
        random.choice(p['kualitas']) + ',',
        random.choice(p['pengiriman']) + '.',
        random.choice(p['rekomendasi']),
    ])
    return kalimat


def buat_kalimat_kecewa():
    p = FRAGMEN_KECEWA
    kalimat = ' '.join([
        random.choice(p['pembuka']),
        'produk ini:',
        random.choice(p['masalah']) + ',',
        random.choice(p['pengiriman']) + '.',
        random.choice(p['penutup']),
    ])
    return kalimat


def buat_kalimat_netral():
    p = FRAGMEN_NETRAL
    kalimat = ' '.join([
        random.choice(p['pembuka']),
        random.choice(p['kualitas']) + '.',
        random.choice(p['catatan']) + '.',
    ])
    return kalimat


def buat_kalimat_tanya():
    kalimat = random.choice(FRAGMEN_TANYA['kalimat'])
    tambahan = random.choice([
        ' Mohon info ya.',
        ' Terima kasih.',
        ' Ditunggu jawabannya.',
        '',
    ])
    return kalimat + tambahan


def generate_review_pelanggan(n=500):
    """
    Buat dataset review pelanggan.
    Cluster: 0=Puas(45%), 1=Kecewa(25%), 2=Netral(20%), 3=Pertanyaan(10%)
    """
    rows = []
    distribusi = [
        (int(n * 0.45), 'Puas',       buat_kalimat_puas,   0, (4, 5)),
        (int(n * 0.25), 'Kecewa',     buat_kalimat_kecewa, 1, (1, 2)),
        (int(n * 0.20), 'Netral',     buat_kalimat_netral, 2, (3, 3)),
        (int(n * 0.10), 'Pertanyaan', buat_kalimat_tanya,  3, (3, 4)),
    ]

    cid = 1
    for n_k, label, gen_func, cluster_id, rating_range in distribusi:
        for _ in range(n_k):
            rows.append({
                'customer_id'      : f'CUST{cid:04d}',
                'review_text'      : gen_func(),
                'rating'           : random.randint(*rating_range),
                'product_category' : random.choice(KATEGORI_PRODUK),
                'cluster_true'     : cluster_id,
                'sentimen_true'    : label,
            })
            cid += 1

    # Acak urutan
    df = pd.DataFrame(rows).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return df


# ============================================================
# DATASET 2: FEEDBACK KARYAWAN (300 baris)
# Cluster: Engaged / Disengaged / Burnout
# ============================================================

FRAGMEN_ENGAGED = {
    'kalimat': [
        'Saya merasa sangat termotivasi bekerja di perusahaan ini.',
        'Tim kami solid dan saling mendukung satu sama lain.',
        'Saya bangga menjadi bagian dari perusahaan ini.',
        'Ada banyak kesempatan untuk berkembang di sini.',
        'Saya senang dengan pekerjaan saya dan tantangannya.',
        'Manajemen sangat supportif dan terbuka terhadap ide-ide baru.',
        'Work environment di sini sangat positif dan menyenangkan.',
        'Saya merasa dihargai dan kontribusi saya diakui.',
        'Peluang karir dan pengembangan diri sangat terbuka lebar.',
        'Saya excited dengan proyek-proyek yang sedang dikerjakan.',
        'Atasan saya adalah mentor yang luar biasa dan inspiratif.',
        'Saya merekomendasikan perusahaan ini kepada teman-teman saya.',
    ],
}

FRAGMEN_DISENGAGED = {
    'kalimat': [
        'Pekerjaan ini terasa monoton dan membosankan setiap hari.',
        'Saya merasa tidak dihargai atas usaha yang sudah saya lakukan.',
        'Tidak ada kesempatan untuk berkembang dan naik jabatan.',
        'Manajemen tidak transparan dan sering berubah keputusan.',
        'Saya merasa pekerjaan ini tidak sesuai dengan passion saya.',
        'Kompensasi dan benefit tidak sebanding dengan beban kerja.',
        'Komunikasi antar divisi sangat buruk dan tidak terkoordinasi.',
        'Tidak ada feedback yang berarti dari atasan saya.',
        'Budaya kerja di sini sangat toxic dan tidak nyaman.',
        'Saya sudah mulai mencari pekerjaan lain yang lebih baik.',
        'Kontribusi saya tidak pernah diakui oleh manajemen.',
        'Kebijakan perusahaan sering tidak masuk akal dan bikin frustrasi.',
    ],
}

FRAGMEN_BURNOUT = {
    'kalimat': [
        'Saya sangat kelelahan dan butuh cuti panjang segera.',
        'Tekanan kerja sudah melebihi batas kemampuan saya.',
        'Workload yang berlebihan membuat saya tidak bisa work-life balance.',
        'Saya merasa stress dan overwhelmed setiap hari kerja.',
        'Jam kerja yang terlalu panjang membuat saya tidak sehat.',
        'Saya sering lembur tanpa kompensasi yang layak.',
        'Mental health saya mulai terganggu akibat tekanan pekerjaan.',
        'Saya tidak punya waktu untuk keluarga karena selalu overwork.',
        'Beban kerja 3 orang hanya ditanggung saya sendiri.',
        'Saya sudah beberapa kali mengajukan resign karena kelelahan.',
        'Tidak ada support sistem yang memadai untuk mengatasi stress.',
        'Saya merasa terbakar habis dan tidak ada energi tersisa.',
    ],
}

DEPARTEMEN = ['Engineering', 'Marketing', 'Finance', 'HR', 'Operations', 'Sales', 'Product']


def generate_feedback_karyawan(n=300):
    """
    Buat dataset feedback karyawan.
    Cluster: 0=Engaged(40%), 1=Disengaged(35%), 2=Burnout(25%)
    """
    rows = []
    distribusi = [
        (int(n * 0.40), FRAGMEN_ENGAGED,    0, 'Engaged',    (6, 10)),
        (int(n * 0.35), FRAGMEN_DISENGAGED, 1, 'Disengaged', (2, 5)),
        (int(n * 0.25), FRAGMEN_BURNOUT,    2, 'Burnout',    (1, 4)),
    ]

    eid = 1
    for n_k, fragmen, cluster_id, label, skor_range in distribusi:
        for _ in range(n_k):
            # Kadang gabungkan 2 kalimat
            kalimat1 = random.choice(fragmen['kalimat'])
            if random.random() > 0.5:
                kalimat2 = random.choice(fragmen['kalimat'])
                teks = kalimat1 + ' ' + kalimat2
            else:
                teks = kalimat1

            rows.append({
                'employee_id'   : f'EMP{eid:04d}',
                'feedback_text' : teks,
                'engagement_score' : random.randint(*skor_range),
                'department'    : random.choice(DEPARTEMEN),
                'tenure_years'  : round(random.uniform(0.5, 15), 1),
                'cluster_true'  : cluster_id,
                'label_true'    : label,
            })
            eid += 1

    df = pd.DataFrame(rows).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return df


# ============================================================
# MAIN: Buat dan simpan kedua dataset
# ============================================================
if __name__ == '__main__':
    output_dir = os.path.dirname(os.path.abspath(__file__))

    print('Membuat dataset...')

    # Dataset 1: Review Pelanggan
    df_review = generate_review_pelanggan(n=500)
    path_review = os.path.join(output_dir, 'review_pelanggan.csv')
    df_review.to_csv(path_review, index=False, encoding='utf-8')
    print(f'✅ review_pelanggan.csv — {df_review.shape[0]} baris, kolom: {list(df_review.columns)}')
    print(f'   Distribusi cluster: {df_review["cluster_true"].value_counts().to_dict()}')

    # Dataset 2: Feedback Karyawan
    df_feedback = generate_feedback_karyawan(n=300)
    path_feedback = os.path.join(output_dir, 'feedback_karyawan.csv')
    df_feedback.to_csv(path_feedback, index=False, encoding='utf-8')
    print(f'✅ feedback_karyawan.csv — {df_feedback.shape[0]} baris, kolom: {list(df_feedback.columns)}')
    print(f'   Distribusi cluster: {df_feedback["cluster_true"].value_counts().to_dict()}')

    print('\nContoh teks tiap cluster (Review Pelanggan):')
    for k in sorted(df_review['cluster_true'].unique()):
        contoh = df_review[df_review['cluster_true'] == k]['review_text'].iloc[0]
        label  = df_review[df_review['cluster_true'] == k]['sentimen_true'].iloc[0]
        print(f'  [{label}] {contoh[:80]}...')
