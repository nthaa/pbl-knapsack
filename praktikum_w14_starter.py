"""PRAKTIKUM MINGGU 14 - berkas STARTER (Bagian A, individu).
Aturan: AI boleh dipakai sebagai alat bantu, tetapi Anda harus dapat menjelaskan setiap baris kode yang
dikumpulkan secara lisan kepada dosen/asisten (verifikasi lisan).
Sistem Cerdas (AI-201), Praktikum Minggu 14: Perbandingan Data-Driven, Pengujian, dan Penyempurnaan (PBL Checkpoint 4).
Bagian di luar TODO adalah alat bantu yang diberikan; jangan diubah.
Bagian A memerlukan NumPy dan scikit-learn (hanya untuk A6 dan uji jalan). Jalankan: python praktikum_w14_starter.py
"""
import numpy as np

# ====================== BAGIAN A: ALAT EVALUASI (lengkapi bagian TODO) ======================
def confusion_matrix(y_benar, y_prediksi, kelas):
    """Confusion matrix: baris = kelas sebenarnya, kolom = kelas prediksi."""
    nomor = {k: i for i, k in enumerate(kelas)}      # kamus: nama kelas -> nomor baris/kolom
    cm = np.zeros((len(kelas), len(kelas)), dtype=int)
    for benar, prediksi in zip(y_benar, y_prediksi):
        cm[nomor[benar], nomor[prediksi]] += 1       # tambah 1 pada sel (sebenarnya, prediksi)
    return cm

def metrik_per_kelas(cm):
    """Presisi, recall, dan F1 untuk tiap kelas (pembagi nol menghasilkan 0)."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)                                 # benar: sel diagonal
    jumlah_prediksi = cm.sum(axis=0)                 # jumlah per kolom = semua yang diprediksi kelas itu
    jumlah_sebenarnya = cm.sum(axis=1)               # jumlah per baris = semua yang sebenarnya kelas itu
    presisi = np.divide(tp, jumlah_prediksi, out=np.zeros_like(tp), where=jumlah_prediksi > 0)
    recall = np.divide(tp, jumlah_sebenarnya, out=np.zeros_like(tp), where=jumlah_sebenarnya > 0)
    pembilang, penyebut = 2 * presisi * recall, presisi + recall
    f1 = np.divide(pembilang, penyebut, out=np.zeros_like(tp), where=penyebut > 0)
    return presisi, recall, f1

def akurasi_f1makro(cm):
    """Akurasi dan F1 makro."""
    cm = np.asarray(cm, dtype=float)
    akurasi = np.trace(cm) / cm.sum()                # jumlah diagonal / jumlah seluruh sel
    f1_makro = metrik_per_kelas(cm)[2].mean()        # rata-rata F1 semua kelas
    return float(akurasi), float(f1_makro)

def mae_rmse(y, y_prediksi):
    """MAE dan RMSE untuk regresi."""
    selisih = np.asarray(y, float) - np.asarray(y_prediksi, float)
    return float(np.abs(selisih).mean()), float(np.sqrt((selisih ** 2).mean()))

def bagi_latih_uji(y, rasio_uji=0.3, seed=42):
    """Pembagian berstrata: tiap kelas dibagi sendiri-sendiri."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)                # pengacak dengan seed tercatat
    idx_uji = []
    for k in np.unique(y):
        idx = np.where(y == k)[0]                    # nomor baris milik kelas k
        idx = rng.permutation(idx)                   # diacak
        jumlah_uji = int(round(rasio_uji * len(idx)))
        idx_uji.extend(idx[:jumlah_uji])             # sebagian pertama menjadi data uji
    idx_uji = np.sort(np.array(idx_uji))
    idx_latih = np.setdiff1d(np.arange(len(y)), idx_uji)   # sisanya data latih (terurut)
    return idx_latih, idx_uji

def pohon_ke_aturan(model, nama_fitur, nama_kelas):
    """Setiap jalur dari akar ke daun menjadi satu aturan JIKA-MAKA."""
    pohon = model.tree_
    aturan = []
    def telusuri(simpul, syarat):
        kiri, kanan = pohon.children_left[simpul], pohon.children_right[simpul]
        if kiri == -1:                               # -1 berarti daun (ujung pohon)
            aturan.append((syarat, nama_kelas[int(np.argmax(pohon.value[simpul][0]))]))
            return
        nama, batas = nama_fitur[pohon.feature[simpul]], pohon.threshold[simpul]
        telusuri(kiri, syarat + [f'{nama} <= {batas:.2f}'])     # cabang kiri
        telusuri(kanan, syarat + [f'{nama} > {batas:.2f}'])     # cabang kanan
    telusuri(0, [])
    return aturan

# ====================== ALAT BANTU YANG DIBERIKAN (JANGAN DIUBAH) ======================
def cek(nama, fungsi, acuan, toleransi=1e-3):
    try:
        hasil = fungsi()
    except NotImplementedError:
        print(f'[ BELUM ] {nama}'); return
    except Exception as e:
        print(f'[ ERROR ] {nama}: {type(e).__name__}: {e}'); return
    if isinstance(acuan, (list, tuple, np.ndarray)) and len(acuan) and not isinstance(acuan[0], (str, tuple, list)):
        ok = np.allclose(np.asarray(hasil, float), np.asarray(acuan, float), atol=toleransi); tampil = np.round(np.asarray(hasil, float), 4).tolist()
    elif isinstance(acuan, (str, bool, list, tuple)):
        ok = hasil == acuan; tampil = hasil
    else:
        ok = abs(float(hasil) - acuan) <= toleransi; tampil = round(float(hasil), 4)
    print(f'[ {"LULUS " if ok else "GAGAL "}] {nama}: hasil = {tampil!r} (acuan {acuan!r})')

def _sifat_pembagian():
    y = np.array([0] * 60 + [1] * 40)
    a1, b1 = bagi_latih_uji(y, 0.3, 7); a2, b2 = bagi_latih_uji(y, 0.3, 7); a3, b3 = bagi_latih_uji(y, 0.3, 8)
    return dict(jumlah=(len(a1), len(b1)), terpisah=len(set(a1) & set(b1)) == 0 and len(set(a1) | set(b1)) == 100,
                strata=(int((y[b1] == 0).sum()), int((y[b1] == 1).sum())), ulang=bool(np.array_equal(b1, b2)),
                beda_seed=not np.array_equal(b1, b3), terurut=bool(np.all(np.diff(b1) > 0) and np.all(np.diff(a1) > 0)))

def _aturan_uji():
    from sklearn.tree import DecisionTreeClassifier
    X = np.array([[0.], [1.], [2.], [3.]]); y = np.array([0, 0, 1, 1])
    m = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    return pohon_ke_aturan(m, ['x'], ['rendah', 'tinggi'])

if __name__ == '__main__':
    print('--- Bagian A (acuan: Bab 6 subbab 3.23-3.25)')
    CM3 = [[55, 7, 0], [3, 50, 3], [0, 10, 22]]
    _yb = ['a', 'a', 'b', 'b', 'b', 'c']; _yp = ['a', 'b', 'b', 'b', 'c', 'c']
    cek('A1 confusion matrix 3 kelas', lambda: confusion_matrix(_yb, _yp, ['a', 'b', 'c']).tolist(), [[1, 1, 0], [0, 2, 1], [0, 0, 1]])
    cek('A1 urutan kelas mengikuti daftar', lambda: confusion_matrix(_yb, _yp, ['c', 'b', 'a']).tolist(), [[1, 0, 0], [1, 2, 0], [0, 1, 1]])
    cek('A2 presisi 3 kelas (Bab 6 subbab 3.25)', lambda: metrik_per_kelas(CM3)[0], [0.948, 0.746, 0.880])
    cek('A2 recall 3 kelas', lambda: metrik_per_kelas(CM3)[1], [0.887, 0.893, 0.688])
    cek('A2 F1 3 kelas', lambda: metrik_per_kelas(CM3)[2], [0.917, 0.813, 0.772])
    cek('A2 pembagi nol (kelas 2 tak pernah diprediksi)', lambda: metrik_per_kelas([[5, 0], [5, 0]])[2], [0.667, 0.0])
    cek('A3 akurasi 3 kelas', lambda: akurasi_f1makro(CM3)[0], 0.8467)
    cek('A3 F1 makro 3 kelas', lambda: akurasi_f1makro(CM3)[1], 0.834)
    cek('A3 dua kelas TP40 FN10 FP5 TN45: F1 kelas positif', lambda: metrik_per_kelas([[40, 10], [5, 45]])[2][0], 0.842)
    cek('A4 MAE', lambda: mae_rmse([70, 80, 60], [65, 85, 62])[0], 4.0)
    cek('A4 RMSE', lambda: mae_rmse([70, 80, 60], [65, 85, 62])[1], 4.2426)
    cek('A5 jumlah latih dan uji (60/40, 30 persen)', lambda: _sifat_pembagian()['jumlah'], (70, 30))
    cek('A5 uji berstrata (18 kelas 0, 12 kelas 1)', lambda: _sifat_pembagian()['strata'], (18, 12))
    cek('A5 latih dan uji terpisah dan lengkap', lambda: _sifat_pembagian()['terpisah'], True)
    cek('A5 seed sama menghasilkan pembagian sama', lambda: _sifat_pembagian()['ulang'], True)
    cek('A5 seed berbeda menghasilkan pembagian berbeda', lambda: _sifat_pembagian()['beda_seed'], True)
    cek('A5 indeks terurut menaik', lambda: _sifat_pembagian()['terurut'], True)
    cek('A6 pohon menjadi aturan', lambda: _aturan_uji(), [(['x <= 1.50'], 'rendah'), (['x > 1.50'], 'tinggi')])