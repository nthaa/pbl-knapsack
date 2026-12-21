"""TEMPLAT PROYEK KELOMPOK Checkpoint 3: lengkapi bagian bertanda TODO (P9-P13).
Sistem Cerdas (AI-201), PBL Checkpoint 3 (Minggu 13): INTEGRASI SPK ke dalam proyek kelompok.
Bagian "ALAT BANTU YANG DIBERIKAN" jangan diubah.
Prasyarat: proyek_template.py (CP1) dan proyek_cp2_template.py (CP2) terisi,
          praktikum_w11_starter.py dan praktikum_w13_starter.py (Bagian A) LULUS; semua di folder yang sama.
Jalankan: python proyek_cp3_template.py
Keluaran: hasil_uji_cp3.csv, log_keputusan.csv, hasil_cp3.json
"""
import json
import numpy as np
from praktikum_w13_starter import (sugeno_orde0, kategori_skor, perlu_ditinjau, kontribusi_aturan, susun_penjelasan,
                     catat_keputusan, simpan_log, periksa_cakupan, trap, tri)
from praktikum_w11_starter import jalankan_ga, jalankan_pso
from proyek_cp2_template import basis_konfig, KONFIGURASI_FINAL
from proyek_template import buat_individu, ALGORITMA

# ============ 1. SPK: RULE-BASED ATAU FUZZY (P9) ============
# TODO P9a: pilih JENIS_SPK ('fuzzy' atau 'aturan') dan lengkapi data SPK Anda.
#   Fuzzy: HIMPUNAN_SPK = {variabel: {term: fungsi(x)}}, ATURAN_SPK = [(nama, [(variabel, term), ...], z)],
#          AMBANG (menaik), LABEL (panjang = panjang AMBANG + 1), RENTANG = {variabel: (min, maks)}; isi VERSI_ATURAN.
#   Aturan crisp: isi JENIS_SPK = 'aturan' dan tulis spk_aturan di bawah.
JENIS_SPK = 'fuzzy'
VERSI_ATURAN = 'v1.0'

# SPK prioritas barang: dua masukan (stok dalam unit, sisa hari sebelum kadaluarsa dalam hari), keluaran skor 0-100.
# Partisi tiap variabel dibuat jumlah keanggotaannya = 1 di mana pun (normal, overlap 50 persen, tanpa celah).
HIMPUNAN_SPK = {
    'stok': {'rendah': lambda x: trap(x, 0, 0, 10, 30),
             'sedang': lambda x: tri(x, 10, 30, 50),
             'tinggi': lambda x: trap(x, 30, 50, 60, 60)},
    'sisa_hari': {'segera': lambda x: trap(x, 0, 0, 15, 45),
                  'sedang': lambda x: tri(x, 15, 45, 90),
                  'lama': lambda x: trap(x, 45, 90, 120, 120)},
}
# Sembilan aturan (stok x sisa hari). Konsekuen z (Sugeno orde nol) naik bila stok naik dan turun bila sisa hari naik.
_Z = {('rendah', 'segera'): 35, ('rendah', 'sedang'): 15, ('rendah', 'lama'): 5,
      ('sedang', 'segera'): 60, ('sedang', 'sedang'): 40, ('sedang', 'lama'): 20,
      ('tinggi', 'segera'): 90, ('tinggi', 'sedang'): 65, ('tinggi', 'lama'): 40}
ATURAN_SPK = [(f'{s}-{h}', [('stok', s), ('sisa_hari', h)], z) for (s, h), z in _Z.items()]
AMBANG, LABEL = [30, 60], ['rendah', 'sedang', 'tinggi']     # skor < 30 rendah; 30-59,99 sedang; >= 60 tinggi
RENTANG = {'stok': (0, 60), 'sisa_hari': (0, 120)}           # semesta pemeriksaan cakupan (sesuai rentang data)

def spk_aturan(masukan):
    """Hanya dipakai bila JENIS_SPK = 'aturan'. Kembalikan {'kategori': ..., 'aktif': [nama aturan yang terpicu], 'tinjau': bool}."""
    raise NotImplementedError   # TODO P9b: tulis hanya bila SPK Anda berupa aturan crisp

# ============ 2. INTEGRASI DENGAN OPTIMISASI (P10) ============
# TODO P10: pilih POLA ('A', 'B', atau 'C'; Bab 6 subbab 3.6) dan tulis penghubungnya.
#   fitness_integrasi(ind): fungsi fitness (DIMAKSIMALKAN) yang sudah memuat peran SPK.
#     Pola A: boleh sama dengan fitness Checkpoint 1; Pola B: skor SPK memengaruhi fungsi objektif;
#     Pola C: fitness = -galat SPK dengan parameter dari ind terhadap data berlabel.
#   pasca_proses(solusi): daftar masukan SPK yang akan dinilai dari solusi terbaik (Pola A), atau [] bila tidak dipakai.
POLA = 'B'
# Pola B: SPK menilai tiap barang (skor 0-100) -> skor diubah menjadi pengali nilai -> GA mengoptimalkan nilai efektif.
# Instans terintegrasi: N barang pertama pada barang_prioritas.csv (memuat nilai, berat, stok, sisa hari).
import csv, os
from proyek_template import N as N_BARANG, LAMBDA as LAMBDA_ASLI
_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_DIR, 'barang_prioritas.csv')) as _f:
    _baris = list(csv.DictReader(_f))[:N_BARANG]
NILAI_ASLI = np.array([int(b['nilai']) for b in _baris], float)
BERAT_INT = np.array([int(b['berat']) for b in _baris])
KAPASITAS_INT = int(0.4 * BERAT_INT.sum())            # 40 persen total berat, sama dengan aturan Checkpoint 1
PENGALI_MIN, PENGALI_MAX = 0.4, 1.6                   # skor 0 -> pengali 0,4; skor 100 -> pengali 1,6

def pengali_dari_skor(skor, pmin=None, pmax=None):
    pmin = PENGALI_MIN if pmin is None else pmin; pmax = PENGALI_MAX if pmax is None else pmax
    return pmin + (pmax - pmin) * np.asarray(skor, float) / 100.0

SKOR_BARANG = np.array([sugeno_orde0(HIMPUNAN_SPK, ATURAN_SPK, {'stok': float(b['stok']), 'sisa_hari': float(b['sisa_hari_kadaluarsa'])})[0]
                        for b in _baris])             # satu skor SPK per barang
NILAI_EFEKTIF = NILAI_ASLI * pengali_dari_skor(SKOR_BARANG)
LAMBDA_INT = float(np.ceil((NILAI_EFEKTIF / BERAT_INT).max()) + 1)   # penalti > rasio nilai efektif/berat tertinggi

def fitness_integrasi(ind):
    """Knapsack dengan nilai efektif (nilai asli x pengali dari skor SPK) dan penalti kelebihan berat."""
    ind = np.asarray(ind)
    kelebihan = max(0, int((ind * BERAT_INT).sum()) - KAPASITAS_INT)
    return float((ind * NILAI_EFEKTIF).sum()) - LAMBDA_INT * kelebihan

def fitness_tanpa_spk(ind):
    """Pembanding tanpa SPK: instans sama, nilai asli (pengali 1 untuk semua barang)."""
    ind = np.asarray(ind)
    kelebihan = max(0, int((ind * BERAT_INT).sum()) - KAPASITAS_INT)
    return float((ind * NILAI_ASLI).sum()) - LAMBDA_ASLI * kelebihan

def pasca_proses(solusi):
    return []      # tidak dipakai pada Pola B

# ============ 3. UJI UNIT ATURAN (P11) ============
# TODO P11: tulis uji unit; untuk SPK fuzzy: masukan, skor hasil hitungan tangan, kategori, dan (opsional) daftar nama aturan aktif
#   {'masukan': {...}, 'skor': ..., 'kategori': '...', 'aktif': ['nama', ...] atau None}.
#   Untuk SPK aturan crisp: skor boleh None; minimal satu uji per aturan (minimal 8 aturan pada Lapisan 2).
# Nilai harapan dihitung dengan tangan (lihat laporan, hitungan lengkap pada masukan stok 40 dan sisa hari 30).
# Sembilan uji pertama memicu tepat satu aturan (w = 1) sehingga skor sama dengan z aturan itu: satu uji per aturan.
UJI_UNIT = [
    {'masukan': {'stok': 40, 'sisa_hari': 30}, 'skor': 63.75, 'kategori': 'tinggi',
     'aktif': ['sedang-segera', 'sedang-sedang', 'tinggi-segera', 'tinggi-sedang']},   # hitungan manual lengkap
    {'masukan': {'stok': 0, 'sisa_hari': 0}, 'skor': 35.0, 'kategori': 'sedang', 'aktif': ['rendah-segera']},
    {'masukan': {'stok': 0, 'sisa_hari': 45}, 'skor': 15.0, 'kategori': 'rendah', 'aktif': ['rendah-sedang']},
    {'masukan': {'stok': 0, 'sisa_hari': 120}, 'skor': 5.0, 'kategori': 'rendah', 'aktif': ['rendah-lama']},
    {'masukan': {'stok': 30, 'sisa_hari': 0}, 'skor': 60.0, 'kategori': 'tinggi', 'aktif': ['sedang-segera']},
    {'masukan': {'stok': 30, 'sisa_hari': 45}, 'skor': 40.0, 'kategori': 'sedang', 'aktif': ['sedang-sedang']},
    {'masukan': {'stok': 30, 'sisa_hari': 120}, 'skor': 20.0, 'kategori': 'rendah', 'aktif': ['sedang-lama']},
    {'masukan': {'stok': 60, 'sisa_hari': 0}, 'skor': 90.0, 'kategori': 'tinggi', 'aktif': ['tinggi-segera']},
    {'masukan': {'stok': 60, 'sisa_hari': 45}, 'skor': 65.0, 'kategori': 'tinggi', 'aktif': ['tinggi-sedang']},
    {'masukan': {'stok': 60, 'sisa_hari': 120}, 'skor': 40.0, 'kategori': 'sedang', 'aktif': ['tinggi-lama']},
    {'masukan': {'stok': 45, 'sisa_hari': 45}, 'skor': 58.75, 'kategori': 'sedang', 'aktif': ['sedang-sedang', 'tinggi-sedang']},
    {'masukan': {'stok': 35, 'sisa_hari': 60}, 'skor': 39.7222222, 'kategori': 'sedang',
     'aktif': ['sedang-sedang', 'sedang-lama', 'tinggi-sedang', 'tinggi-lama']},
]

# ============ 4. SKENARIO UJI AWAL (P12) ============
# TODO P12: lima skenario wajib (kategori, masukan): tipikal, batas bawah semesta, batas atas semesta,
#           daerah transisi antarterm, dan kombinasi ekstrem. Masukan berupa dict seperti pada UJI_UNIT.
SKENARIO = [
    ('tipikal', {'stok': 35, 'sisa_hari': 60}),
    ('batas bawah semesta', {'stok': 0, 'sisa_hari': 0}),
    ('batas atas semesta', {'stok': 60, 'sisa_hari': 120}),
    ('transisi antarterm', {'stok': 45, 'sisa_hari': 45}),
    ('kombinasi ekstrem', {'stok': 60, 'sisa_hari': 0}),
]

# ============ 5. DEMONSTRASI OVERRIDE (P13) ============
# TODO P13: dict {nomor skenario (mulai 0): (keputusan akhir manusia, alasan)}; minimal satu entri yang berbeda dari rekomendasi
OVERRIDE = {
    3: ('tinggi', 'Skor 58,75 hanya 1,25 poin di bawah ambang tinggi (60) dan stok 45 unit sudah mendekati batas atas; '
                  'pengelola gudang menaikkan ke prioritas tinggi agar barang segera diproses.'),
}

# ============ ALAT BANTU YANG DIBERIKAN (JANGAN DIUBAH) ============
def spk(masukan):
    """Satu pintu penilaian SPK: mengembalikan dict skor, kategori, tinjau, aktif (daftar dict aturan aktif)."""
    if JENIS_SPK == 'fuzzy':
        skor, aktif = sugeno_orde0(HIMPUNAN_SPK, ATURAN_SPK, masukan)
        return {'skor': skor, 'kategori': kategori_skor(skor, AMBANG, LABEL), 'tinjau': perlu_ditinjau(skor, AMBANG), 'aktif': aktif}
    r = spk_aturan(masukan)
    return {'skor': None, 'kategori': r['kategori'], 'tinjau': r.get('tinjau', False), 'aktif': [{'nama': n} for n in r['aktif']]}

def jalankan_uji_unit():
    if not UJI_UNIT:
        print('[ BELUM ] UJI_UNIT kosong (TODO P11)'); return False
    semua = True
    for i, u in enumerate(UJI_UNIT, 1):
        try:
            r = spk(u['masukan'])
        except NotImplementedError:
            print('[ BELUM ] SPK belum diisi'); return False
        except Exception as e:
            print(f'[ ERROR ] uji unit {i}: {type(e).__name__}: {e}'); semua = False; continue
        ok = r['kategori'] == u['kategori']
        if u.get('skor') is not None and r['skor'] is not None: ok = ok and abs(r['skor'] - u['skor']) <= 1e-6
        if u.get('aktif') is not None: ok = ok and sorted(a['nama'] for a in r['aktif']) == sorted(u['aktif'])
        semua = semua and ok
        sk = '-' if r['skor'] is None else f'{r["skor"]:.3f}'
        print(f'[ {"LULUS " if ok else "GAGAL "}] uji unit {i}: skor {sk}, kategori {r["kategori"]} (diharapkan {u.get("skor")}, {u["kategori"]})')
    return semua

def jalankan_cakupan():
    if JENIS_SPK != 'fuzzy' or not RENTANG:
        print('(pemeriksaan cakupan hanya untuk SPK fuzzy dengan RENTANG terisi)'); return None
    celah = periksa_cakupan(HIMPUNAN_SPK, RENTANG)
    for v, c in celah.items(): print(f'  cakupan {v}: ' + ('tidak ada celah' if not c else f'CELAH pada {c[:5]}...'))
    return all(not c for c in celah.values())

def jalankan_pipeline(n_seed=10):
    konfig = {**basis_konfig(), **KONFIGURASI_FINAL}; hasil = []; terbaik = (None, -1e18)
    for s in range(n_seed):
        if ALGORITMA == 'GA':
            ind, f, _, _ = jalankan_ga(fitness_integrasi, buat_individu, seed=s, **konfig)
        else:
            ind, f, _ = jalankan_pso(fitness_integrasi, maksimalkan=True, seed=s, **{k: v for k, v in konfig.items() if k != 'w_menurun'})
        hasil.append(f)
        if f > terbaik[1]: terbaik = (ind, f)
    x = np.asarray(hasil, float)
    print(f'optimisasi terintegrasi (pola {POLA}), {n_seed} seed: terbaik {x.max():.3f}, terburuk {x.min():.3f}, rata-rata {x.mean():.3f}, sd {x.std(ddof=1):.3f}')
    return terbaik, x

def jalankan_skenario():
    if not SKENARIO:
        print('[ BELUM ] SKENARIO kosong (TODO P12)'); return []
    import csv
    baris = []
    for i, (kat, m) in enumerate(SKENARIO):
        r = spk(m)
        pen = susun_penjelasan(r['skor'], r['kategori'], r['aktif'], AMBANG) if r['skor'] is not None else 'aturan: ' + ', '.join(a['nama'] for a in r['aktif'])
        baris.append({'no': i, 'skenario': kat, 'masukan': m, 'skor': r['skor'], 'kategori': r['kategori'], 'tinjau': r['tinjau'], 'penjelasan': pen})
        sk = '-' if r['skor'] is None else f'{r["skor"]:.2f}'
        print(f'  [{i}] {kat:<22} skor {sk:>7}  kategori {r["kategori"]:<8} perlu ditinjau: {r["tinjau"]}')
    with open('hasil_uji_cp3.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['no', 'skenario', 'masukan', 'skor', 'kategori', 'perlu_ditinjau', 'penjelasan'])
        for b in baris: w.writerow([b['no'], b['skenario'], json.dumps(b['masukan'], ensure_ascii=False), b['skor'], b['kategori'], b['tinjau'], b['penjelasan']])
    print('tersimpan: hasil_uji_cp3.csv')
    return baris

def jalankan_override(baris):
    log = []
    for b in baris:
        keputusan, alasan = OVERRIDE.get(b['no'], (None, ''))
        catat_keputusan(log, b['masukan'], VERSI_ATURAN, b['kategori'], keputusan, alasan)
    jumlah = sum(1 for c in log if c['override'])
    print(f'audit log: {len(log)} catatan, {jumlah} override'); simpan_log('log_keputusan.csv', log)
    return log

if __name__ == '__main__':
    ringkasan = {'jenis_spk': JENIS_SPK, 'pola_integrasi': POLA, 'versi_aturan': VERSI_ATURAN}
    print('--- Uji unit aturan'); ringkasan['uji_unit_lulus'] = bool(jalankan_uji_unit())
    print('--- Cakupan partisi (titik mati)'); ringkasan['cakupan_tanpa_celah'] = jalankan_cakupan()
    print('--- Optimisasi terintegrasi')
    try:
        (_, f), x = jalankan_pipeline(); ringkasan['optimisasi'] = {'terbaik': float(x.max()), 'terburuk': float(x.min()), 'rata': float(x.mean())}
    except NotImplementedError:
        print('[ BELUM ] fitness_integrasi belum diisi (TODO P10)')
    except Exception as e:
        print(f'[ ERROR ] optimisasi terintegrasi: {type(e).__name__}: {e}')
    print('--- Skenario uji awal'); baris = jalankan_skenario()
    if baris: print('--- Penjelasan dan override'); jalankan_override(baris)
    with open('hasil_cp3.json', 'w', encoding='utf-8') as f: json.dump(ringkasan, f, indent=2, ensure_ascii=False, default=float)
    print('tersimpan: hasil_cp3.json')
