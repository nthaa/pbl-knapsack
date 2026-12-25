"""PRAKTIKUM MINGGU 14 - TEMPLAT PROYEK (Bagian B dan C, kelompok): lengkapi bagian bertanda TODO P14 sampai P20.
Sistem Cerdas (AI-201), PBL Checkpoint 4: perbandingan SPK dengan pendekatan data-driven, pengujian, dan penyempurnaan.
Aturan: AI boleh dipakai sebagai alat bantu, tetapi setiap anggota harus dapat menjelaskan setiap bagian yang dikumpulkan.
Berkas ini mengimpor praktikum_w14_starter.py (alat evaluasi Bagian A: tempelkan solusi A1-A6 yang sudah LULUS) dan
proyek_cp3_template.py (SPK Checkpoint 3). Letakkan semuanya dalam satu folder bersama berkas data.
Bagian di bawah garis 'ALAT BANTU YANG DIBERIKAN' jangan diubah. Jalankan: python proyek_cp4_template.py
"""
import csv, json, os
import numpy as np
from praktikum_w14_starter import confusion_matrix, metrik_per_kelas, akurasi_f1makro, mae_rmse, bagi_latih_uji, pohon_ke_aturan
from proyek_cp3_template import spk, jalankan_uji_unit, jalankan_skenario, jalankan_cakupan

def cari_berkas(nama):
    for p in ['.', 'untuk_mahasiswa', os.path.join('..', 'untuk_mahasiswa')]:
        if os.path.exists(os.path.join(p, nama)): return os.path.join(p, nama)
    raise FileNotFoundError(nama + ' tidak ditemukan; letakkan berkas dataset pada folder yang sama')

# ============ 1. DATA BERLABEL (P14) ============
JENIS_TUGAS = 'klasifikasi'      # 'klasifikasi' atau 'regresi'
BERKAS_DATA = 'barang_prioritas.csv'   # P14a: data berlabel tema pemilihan barang (500 baris, label prioritas 0 atau 1)
SEED = 42                        # catat pada laporan
KELAS = None                     # klasifikasi: None = urut otomatis; isi urutan bermakna, mis. ['rendah', 'sedang', 'tinggi']
KEDALAMAN_POHON = [1, 2, 3, 4, 6, 8]

def muat_data():
    """Mengembalikan (X, y, nama_fitur). X: larik float (n, d) tanpa kolom id; y: label (klasifikasi: teks atau bilangan
    bulat; regresi: float); nama_fitur: daftar d nama. Fitur turunan (mis. rasio) boleh ditambahkan bila alasannya
    dicatat pada CATATAN_PERUBAHAN atau laporan, dan berlaku adil bagi kedua pendekatan."""
    with open(cari_berkas(BERKAS_DATA), encoding='utf-8') as f:
        baris = list(csv.DictReader(f))
    nama = ['nilai', 'berat', 'stok', 'sisa_hari_kadaluarsa']                 # kolom id dibuang
    X = np.array([[float(b[n]) for n in nama] for b in baris])
    # Fitur turunan: nilai per berat. Alasan (pengetahuan domain): pada masalah knapsack, barang yang nilainya besar
    # untuk setiap satuan berat lebih layak diprioritaskan (kriteria klasik heuristik serakah). Fitur ini
    # tersedia bagi kedua pendekatan (SPK/hibrida dan pohon keputusan).
    X = np.column_stack([X, X[:, 0] / X[:, 1]])
    y = np.array([int(b['prioritas']) for b in baris])
    return X, y, nama + ['rasio']

# ============ 2. ADAPTOR SPK (P15) ============
# Kebijakan pemetaan (ditetapkan sebelum melihat hasil, dicatat pada Tabel 2): kategori SPK sedang atau tinggi
# (skor >= 30, ambang bawah Checkpoint 3) dianggap prioritas (label 1); kategori rendah (skor < 30) bukan prioritas (label 0).
AMBANG_PRIORITAS = 30

def skor_spk(baris):
    """Skor SPK Checkpoint 3 (0-100) untuk satu barang: masukan SPK adalah stok dan sisa hari sebelum kedaluwarsa."""
    return spk({'stok': float(baris['stok']), 'sisa_hari': float(baris['sisa_hari_kadaluarsa'])})['skor']

def spk_prediksi(nama_fitur, baris):
    """Menjalankan SPK Checkpoint 3 untuk satu baris data (dict nama_fitur -> nilai) dan mengembalikan prediksi pada skala
    label dataset: klasifikasi -> salah satu nilai label; regresi -> angka. Aturan pemetaan kategori (atau skor) ke label
    harus ditetapkan dari kebijakan, bukan dicari dari data uji."""
    return int(skor_spk(baris) >= AMBANG_PRIORITAS)

# ============ 3. PENYEMPURNAAN (P17 dan P18), diisi setelah analisis kesalahan ============
VERSI_SPK = 'v1.1'               # v1.0 = SPK Checkpoint 3 saja; v1.1 = SPK + aturan rasio (penyempurnaan satu putaran)

# Batas aturan tambahan, diambil dari data latih saja (langkah 2b): proporsi prioritas menurut kuartil rasio adalah
# 0.01; 0.37; 1.00; 1.00. Kuartil 1 berakhir di rasio 1.93 dan kuartil 3 dimulai di rasio 3.52, dibulatkan menjadi 2.0 dan 3.5.
RASIO_RENDAH = 2.0               # rasio di bawah batas ini -> bukan prioritas (0)
RASIO_TINGGI = 3.5               # rasio pada atau di atas batas ini -> prioritas (1)

def _hibrida(nama_fitur, baris, hasil_spk, rasio_rendah, rasio_tinggi):
    if baris['rasio'] < rasio_rendah: return 0
    if baris['rasio'] >= rasio_tinggi: return 1
    return hasil_spk             # di antara kedua batas (zona abu-abu) tetap mengikuti SPK

def prediksi_hibrida(nama_fitur, baris, hasil_spk):
    """SPK + aturan tambahan dari temuan data latih. hasil_spk adalah keluaran spk_prediksi untuk baris yang sama.
    Awalnya kembalikan hasil_spk apa adanya; ubah setelah analisis kesalahan (hanya berdasarkan data latih)."""
    return _hibrida(nama_fitur, baris, hasil_spk, RASIO_RENDAH, RASIO_TINGGI)

CATATAN_PERUBAHAN = [
    {
        'perubahan':
            ('SPK v1.0 -> hibrida v1.1: tambah aturan rasio nilai/berat. rasio < 2.0 -> 0; rasio >= '
             '3.5 -> 1; di antaranya tetap mengikuti SPK (skor >= 30).'),
        'alasan':
            ('Analisis kesalahan pada data latih menunjukkan label ditentukan hampir seluruhnya oleh '
             'rasio nilai/berat, sedangkan SPK hanya memakai stok dan sisa hari.'),
        'bukti':
            ('Data latih saja: proporsi label 1 menurut kuartil rasio 0.01; 0.37; 1.00; 1.00. Batas '
             '2.0 dan 3.5 dibulatkan dari batas kuartil 1 (1.93) dan awal kuartil 3 (3.52).'),
        'metrik_sebelum':
            'akurasi latih 0.5571, F1 makro latih 0.5321 (SPK v1.0)',
        'metrik_sesudah':
            'akurasi latih 0.8971, F1 makro latih 0.8899 (hibrida v1.1)',
    },
]

# ============ 4. TEMUAN, ANCAMAN VALIDITAS, DAN REKOMENDASI (P16 dan P19) ============
TEMUAN_KESALAHAN = [
    ('SPK Checkpoint 3 salah pada 44.3% data latih (akurasi latih 0.5571, di bawah baseline '
     '0.5971); galat terbesar adalah kelas sebenarnya 0 yang diprediksi 1 (84 dari 350 baris '
     'latih).'),
    ('Pola penyebabnya: label ditentukan oleh rasio nilai/berat, bukan oleh stok atau sisa '
     'hari. Proporsi label 1 menurut kuartil rasio adalah 0.01; 0.37; 1.00; 1.00, sedangkan '
     'menurut kuartil sisa hari hanya 0.60; 0.59; 0.62; 0.57 (hampir datar).'),
    ('Galat SPK tertinggi (0.65) terjadi pada kuartil terendah rasio (0.17 sampai 1.93), '
     'padahal hampir seluruhnya berkelas 0; SPK tidak melihat rasio sehingga tidak dapat '
     'memisahkan barang berkelas 0 pada kuartil ini.'),
]
ANCAMAN_VALIDITAS = [
    ('Data sintetis: label hampir deterministik terhadap rasio nilai/berat sehingga akurasi '
     'pohon (sekitar 0.95) mungkin jauh lebih tinggi daripada pada data nyata yang berderau.'),
    ('Ukuran data uji kecil (150 baris): satu baris setara 0.67 poin persen akurasi, sehingga '
     'selisih kecil antarmodel tidak membuktikan keunggulan.'),
    ('Fitur turunan rasio ditambahkan oleh peneliti setelah mengetahui bahwa label terkait '
     'nilai dan berat; fitur ini diberikan kepada kedua pendekatan, tetapi pilihannya '
     'dipengaruhi pengetahuan tentang dataset.'),
    ('Pemetaan skor SPK ke label (skor >= 30) adalah kebijakan yang ditetapkan sebelum melihat '
     'hasil; ambang lain mengubah akurasi SPK (lihat sensitivitas).'),
    ('Sebagian pengetahuan arah korelasi diperoleh dari seluruh 500 baris pada Checkpoint 3, '
     'dan angka uji putaran pertama sempat terlihat; batas aturan hibrida dipilih dari data '
     'latih saja dan tidak disetel ulang setelah melihat data uji.'),
    'Hanya satu pembagian acak (seed 42); pembagian lain dapat memberi angka berbeda.',
]
REKOMENDASI = ('Direkomendasikan pendekatan hibrida v1.1 dengan manusia dalam putaran '
               '(human-in-the-loop). Hibrida menaikkan akurasi uji SPK dari 0.600 menjadi 0.893 dan '
               'tetap transparan karena aturannya (rasio < 2.0, rasio >= 3.5, selain itu SPK) dapat '
               'dibaca dan dijelaskan kepada pengambil keputusan. Pohon kedalaman 2 sedikit lebih akurat '
               '(0.947) dan dapat dipakai sebagai pembanding, tetapi pada data sintetis ini selisihnya '
               'kecil dan belum tentu berlaku pada data nyata. Pengambil keputusan tetap meninjau barang '
               'di zona abu-abu (rasio 2.0 sampai 3.5) dan kasus berisiko tinggi sebelum keputusan '
               'akhir.')

# ============ 5. UJI SENSITIVITAS (P20) ============
# Tiap entri: 'nama parameter': (daftar_nilai, fungsi) dengan fungsi(nama_fitur, baris, nilai) -> prediksi memakai nilai tersebut
# (mis. ambang kebijakan, batas aturan tambahan). Minimal satu parameter dengan tiga nilai; evaluasi dilakukan pada data latih.
def _hibrida_dengan(ambang=None, rasio_rendah=None, rasio_tinggi=None):
    """Prediksi hibrida dengan satu parameter diubah; parameter lain tetap pada nilai kebijakan."""
    a = AMBANG_PRIORITAS if ambang is None else ambang
    def f(nama_fitur, baris, v):
        spk_label = int(skor_spk(baris) >= (v if ambang is not None else a))
        return _hibrida(nama_fitur, baris, spk_label, v if rasio_rendah is not None else RASIO_RENDAH,
                        v if rasio_tinggi is not None else RASIO_TINGGI)
    return f

SENSITIVITAS = {
    'AMBANG_PRIORITAS (skor SPK untuk label 1, zona abu-abu)': ([20, 30, 45, 60], _hibrida_dengan(ambang=True)),
    'RASIO_RENDAH': ([1.5, 2.0, 2.5], _hibrida_dengan(rasio_rendah=True)),
    'RASIO_TINGGI': ([3.0, 3.25, 3.5, 4.0, 4.5], _hibrida_dengan(rasio_tinggi=True)),
}

# ============ ALAT BANTU YANG DIBERIKAN (JANGAN DIUBAH) ============
def _strata(y):
    y = np.asarray(y)
    if JENIS_TUGAS == 'klasifikasi': return y
    return np.searchsorted(np.quantile(y, [0.25, 0.5, 0.75]), y)      # regresi: strata berdasarkan kuartil nilai target

def _pohon(kedalaman):
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    return (DecisionTreeClassifier if JENIS_TUGAS == 'klasifikasi' else DecisionTreeRegressor)(max_depth=kedalaman, random_state=0)

def _metrik(y, yp, kelas):
    if JENIS_TUGAS == 'klasifikasi':
        cm = confusion_matrix(y, yp, kelas); a, f = akurasi_f1makro(cm)
        return {'akurasi': round(float(a), 4), 'f1_makro': round(float(f), 4)}, cm
    mae, rmse = mae_rmse(y, yp)
    return {'mae': round(float(mae), 4), 'rmse': round(float(rmse), 4)}, None

def _utama(m):                      # satu angka untuk memilih model (makin besar makin baik)
    return m['akurasi'] if 'akurasi' in m else -m['rmse']

def profil_kesalahan(nama, X, y, yp, kelas):
    """Tingkat kesalahan per kuartil tiap fitur (data latih saja). Kuartil dengan kesalahan jauh di atas rata-rata
    menunjuk daerah masukan yang belum ditangani SPK."""
    y = np.asarray(y); yp = np.asarray(yp)
    salah = (y != yp).astype(float) if JENIS_TUGAS == 'klasifikasi' else np.abs(y.astype(float) - yp.astype(float))
    satuan = 'proporsi salah' if JENIS_TUGAS == 'klasifikasi' else 'rata-rata |galat|'
    print(f'  rata-rata keseluruhan ({satuan}): {salah.mean():.3f}')
    for j, n in enumerate(nama):
        batas = np.quantile(X[:, j], [0.25, 0.5, 0.75]); k = np.searchsorted(batas, X[:, j], side='right')
        baris = []
        for q in range(4):
            m = k == q
            if m.sum(): baris.append(f'K{q+1} [{X[m, j].min():.2f}..{X[m, j].max():.2f}] {salah[m].mean():.2f}')
        print(f'  {n:<22}' + ' | '.join(baris))

def profil_label(nama, X, y, kelas):
    """Distribusi label per kuartil tiap fitur (data latih saja): klasifikasi -> proporsi tiap kelas (urutan sama dengan kelas);
    regresi -> rata-rata target. Perubahan label yang tajam antarkuartil menunjuk fitur yang menentukan keputusan."""
    y = np.asarray(y)
    for j, n in enumerate(nama):
        batas = np.quantile(X[:, j], [0.25, 0.5, 0.75]); k = np.searchsorted(batas, X[:, j], side='right'); baris = []
        for q in range(4):
            m = k == q
            if not m.sum(): continue
            isi = '/'.join(f'{(y[m] == c).mean():.2f}' for c in kelas) if kelas is not None else f'{y[m].astype(float).mean():.1f}'
            baris.append(f'K{q+1} {isi}')
        print(f'  {n:<22}' + ' | '.join(baris))

def jalankan_sensitivitas(X, y, nama, la, kelas):
    """Uji sensitivitas satu-faktor-pada-satu-waktu (Bab 3 subbab 3.42, Bab 6 subbab 3.29) pada DATA LATIH: tiap parameter
    divariasikan sendiri, parameter lain tetap. Perubahan metrik yang tidak proporsional besar menandakan sistem terlalu sensitif."""
    if not SENSITIVITAS:
        print('[ BELUM ] SENSITIVITAS kosong (TODO P20)'); return {}
    hasil = {}
    for nm, (nilai, f) in SENSITIVITAS.items():
        print(f'  {nm}:'); hasil[nm] = []
        for v in nilai:
            yp = [f(nama, {n: X[i, j] for j, n in enumerate(nama)}, v) for i in la]
            m, _ = _metrik(y[la], yp, kelas); hasil[nm].append([v, m]); print(f'    {v}: {m}')
    return hasil

def periksa_kelengkapan():
    print('--- Kelengkapan dokumentasi dan uji (P16 sampai P20)')
    for nama, ok in [('P16 TEMUAN_KESALAHAN (minimal 2)', len(TEMUAN_KESALAHAN) >= 2), ('P18 CATATAN_PERUBAHAN (minimal 1)', len(CATATAN_PERUBAHAN) >= 1),
                     ('P19a ANCAMAN_VALIDITAS (minimal 3)', len(ANCAMAN_VALIDITAS) >= 3), ('P19b REKOMENDASI terisi', len(REKOMENDASI.strip()) > 0),
                     ('P20 SENSITIVITAS (minimal 1 parameter dengan 3 nilai)', any(len(v[0]) >= 3 for v in SENSITIVITAS.values()))]:
        print(f'[ {"LULUS " if ok else "BELUM "}] {nama}')

def jalankan_perbandingan():
    X, y, nama = muat_data(); y = np.asarray(y); klf = JENIS_TUGAS == 'klasifikasi'
    kelas = (list(KELAS) if KELAS is not None else sorted(set(y.tolist()))) if klf else None
    la, uj = bagi_latih_uji(_strata(y), 0.3, SEED)
    a, b = bagi_latih_uji(_strata(y[la]), 0.25, SEED); li, va = la[a], la[b]
    print(f'n = {len(y)}; latih {len(la)} (latih inti {len(li)}, validasi {len(va)}), uji {len(uj)}; seed {SEED}')
    print('--- 1. Memilih kedalaman pohon (data validasi; data uji belum disentuh)')
    nilai = {}
    for d in KEDALAMAN_POHON:
        m = _pohon(d).fit(X[li], y[li]); mv, _ = _metrik(y[va], m.predict(X[va]), kelas); nilai[d] = _utama(mv); print(f'  kedalaman {d}: {mv}')
    d_pilih = max(KEDALAMAN_POHON, key=lambda d: (round(nilai[d], 6), -d))
    print(f'  dipilih: kedalaman {d_pilih} (skor validasi terbaik; bila seri, yang terkecil)')
    if d_pilih == max(KEDALAMAN_POHON) and len(KEDALAMAN_POHON) > 1: print('  CATATAN: yang dipilih adalah batas atas daftar kandidat; pertimbangkan menambah kedalaman pada KEDALAMAN_POHON.')
    pohon = _pohon(d_pilih).fit(X[la], y[la])
    def baris(i): return {n: X[i, j] for j, n in enumerate(nama)}
    ps_la = [spk_prediksi(nama, baris(i)) for i in la]; ps_uj = [spk_prediksi(nama, baris(i)) for i in uj]
    ph_la = [prediksi_hibrida(nama, baris(i), p) for i, p in zip(la, ps_la)]; ph_uj = [prediksi_hibrida(nama, baris(i), p) for i, p in zip(uj, ps_uj)]
    if klf:
        nilai_b = max(set(y[la].tolist()), key=y[la].tolist().count); base_la = [nilai_b] * len(la); base_uj = [nilai_b] * len(uj)
    else:
        base_la = [float(np.mean(y[la]))] * len(la); base_uj = [float(np.mean(y[la]))] * len(uj)
    model = {'Baseline (mayoritas/rata-rata)': (base_la, base_uj), 'SPK Checkpoint 3': (ps_la, ps_uj),
             f'Pohon keputusan (kedalaman {d_pilih})': (list(pohon.predict(X[la])), list(pohon.predict(X[uj]))), f'Hibrida {VERSI_SPK}': (ph_la, ph_uj)}
    print('--- 2. Analisis kesalahan SPK (HANYA data latih)')
    profil_kesalahan(nama, X[la], y[la], ps_la, kelas)
    if klf:
        cm = confusion_matrix(y[la], ps_la, kelas).copy(); np.fill_diagonal(cm, 0); i, j = np.unravel_index(cm.argmax(), cm.shape)
        print(f'  kesalahan terbanyak: sebenarnya {kelas[i]} diprediksi {kelas[j]} ({cm[i, j]} dari {len(la)} data latih)')
    print('--- 2b. Distribusi label per kuartil fitur (HANYA data latih; ' + ('proporsi kelas ' + str(kelas) if klf else 'rata-rata target') + ')')
    profil_label(nama, X[la], y[la], kelas)
    print('--- 3. Evaluasi akhir pada data uji (dilakukan sekali)')
    hasil = {}; rows = []
    for nm, (pl, pu) in model.items():
        ml, _ = _metrik(y[la], pl, kelas); mu, cmu = _metrik(y[uj], pu, kelas); hasil[nm] = {'latih': ml, 'uji': mu}
        rows += [[nm, 'latih', json.dumps(ml)], [nm, 'uji', json.dumps(mu)]]
        print(f'  {nm:<34} latih {ml}  uji {mu}')
        if klf and 'Baseline' not in nm: print('    confusion matrix uji (baris = sebenarnya, urutan ' + str(kelas) + '): ' + str(cmu.tolist()) + '; recall per kelas ' + str(np.round(metrik_per_kelas(cmu)[1], 3).tolist()))
    kunci = 'akurasi' if klf else 'rmse'; pn = f'Pohon keputusan (kedalaman {d_pilih})'
    gap = hasil[pn]['latih'][kunci] - hasil[pn]['uji'][kunci] if klf else hasil[pn]['uji'][kunci] - hasil[pn]['latih'][kunci]
    print(f'  kesenjangan latih-uji pohon ({kunci}, positif = lebih buruk pada uji): {gap:+.4f}  (kesenjangan lebar = tanda overfitting)')
    with open('hasil_perbandingan.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['model', 'data', 'metrik']); w.writerows(rows)
    if klf:
        aturan = [' AND '.join(k) + f' -> {c}' for k, c in pohon_ke_aturan(pohon, nama, [str(c) for c in pohon.classes_])]
    else:
        from sklearn.tree import export_text; aturan = export_text(pohon, feature_names=nama).splitlines()
    with open('aturan_pohon.txt', 'w', encoding='utf-8') as f: f.write('\n'.join(aturan))
    print(f'--- 4. Aturan dari pohon ({len(aturan)} baris, disimpan ke aturan_pohon.txt); cuplikan:')
    for r in aturan[:6]: print('  ' + r)
    print('--- 5. Uji regresi SPK (ulang uji unit, skenario, dan cakupan Checkpoint 3)')
    lulus = jalankan_uji_unit()
    try: jalankan_skenario()
    except Exception as e: print(f'[ ERROR ] skenario: {type(e).__name__}: {e}')
    try: jalankan_cakupan()
    except Exception as e: print(f'[ ERROR ] cakupan: {type(e).__name__}: {e}')
    print('--- 6. Sensitivitas parameter (data latih)')
    sens = jalankan_sensitivitas(X, y, nama, la, kelas)
    periksa_kelengkapan()
    with open('hasil_cp4.json', 'w', encoding='utf-8') as f:
        json.dump({'seed': SEED, 'jenis_tugas': JENIS_TUGAS, 'versi_spk': VERSI_SPK, 'kedalaman_pohon': d_pilih, 'hasil': hasil, 'lulus_uji_unit': bool(lulus), 'sensitivitas': sens,
                   'temuan_kesalahan': TEMUAN_KESALAHAN, 'catatan_perubahan': CATATAN_PERUBAHAN, 'ancaman_validitas': ANCAMAN_VALIDITAS,
                   'rekomendasi': REKOMENDASI}, f, ensure_ascii=False, indent=2, default=str)
    print('tersimpan: hasil_perbandingan.csv, aturan_pohon.txt, hasil_cp4.json')

if __name__ == '__main__':
    import traceback
    try:
        jalankan_perbandingan()
    except NotImplementedError as e:
        print(f'[ BELUM ] fungsi {traceback.extract_tb(e.__traceback__)[-1].name} belum diisi (lihat TODO P14 dan P15)')
    except Exception as e:
        print(f'[ ERROR ] {type(e).__name__}: {e}'); traceback.print_exc()

