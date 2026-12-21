"""PRAKTIKUM MINGGU 13 - berkas STARTER (Bagian A, individu): lengkapi bagian bertanda TODO.
Aturan: AI boleh dipakai sebagai alat bantu, tetapi Anda harus dapat menjelaskan setiap baris kode yang
dikumpulkan secara lisan kepada dosen/asisten (verifikasi lisan).
Sistem Cerdas (AI-201), Praktikum Minggu 13: Alat Inti SPK dan Integrasi (PBL Checkpoint 3).
Bagian di luar TODO adalah alat bantu yang diberikan; jangan diubah.
Jalankan: python praktikum_w13_starter.py
"""
import csv, json
import numpy as np

# ====================== BAGIAN A: ALAT INTI SPK (lengkapi bagian TODO) ======================
def normalisasi(nilai, jenis):
    """Normalisasi satu kriteria ke rentang 0 sampai 1 (Bab 6 subbab 3.10): jenis 'manfaat' -> x / maksimum;
    jenis 'biaya' -> minimum / x. Mengembalikan larik NumPy."""
    x = np.asarray(nilai, float)
    if jenis == 'manfaat':
        return x / x.max()              # makin besar makin baik: nilai terbesar mendapat 1
    if jenis == 'biaya':
        return x.min() / x              # makin kecil makin baik: nilai terkecil mendapat 1
    raise ValueError("jenis harus 'manfaat' atau 'biaya'")

def skor_tertimbang(matriks, jenis, bobot):
    """matriks: baris = alternatif, kolom = kriteria; jenis: daftar 'manfaat'/'biaya' per kolom; bobot: jumlah 1.
    Mengembalikan larik skor tertimbang tiap alternatif (normalisasi tiap kolom, kalikan bobot, jumlahkan)."""
    m = np.asarray(matriks, float)
    norm = np.column_stack([normalisasi(m[:, j], jenis[j]) for j in range(m.shape[1])])  # tiap kolom dinormalisasi sendiri
    return norm @ np.asarray(bobot, float)

def sugeno_orde0(himpunan, aturan, masukan):
    """SPK fuzzy Sugeno orde nol dengan AND = min (Bab 4 subbab 3.7-3.9).
    himpunan: {variabel: {term: fungsi(x)}}; aturan: [(nama, [(variabel, term), ...], z)]; masukan: {variabel: nilai}.
    Mengembalikan (skor, aktif); aktif = daftar dict {'nama', 'w', 'z'} untuk aturan yang w-nya > 0 (urutan aturan).
    Bila tidak ada aturan aktif (jumlah w = 0), lempar ValueError."""
    aktif = []
    for nama, premis, z in aturan:
        # firing strength: AND = min dari derajat keanggotaan semua premis
        w = min(himpunan[var][term](masukan[var]) for var, term in premis)
        if w > 0:
            aktif.append({'nama': nama, 'w': w, 'z': z})
    jumlah_w = sum(a['w'] for a in aktif)
    if jumlah_w == 0:
        raise ValueError(f'Tidak ada aturan aktif untuk masukan {masukan} (titik mati)')
    skor = sum(a['w'] * a['z'] for a in aktif) / jumlah_w   # rata-rata terbobot
    return skor, aktif

def kategori_skor(skor, ambang, label):
    """Memetakan skor ke kategori memakai ambang kebijakan yang menaik. len(label) = len(ambang) + 1.
    skor < ambang[0] -> label[0]; ambang[0] <= skor < ambang[1] -> label[1]; dan seterusnya."""
    for batas, nama in zip(ambang, label):
        if skor < batas:            # batas atas tidak termasuk
            return nama
    return label[-1]  

def perlu_ditinjau(skor, ambang, margin=5):
    """True bila skor berada dalam jarak margin dari salah satu ambang (daerah abu-abu, Bab 6 subbab 3.13)."""
    return any(abs(skor - a) <= margin + 1e-9 for a in ambang)   # jarak tepat = margin termasuk; 1e-9 menahan galat desimal

def kontribusi_aturan(aktif):
    """Kontribusi tiap aturan aktif (Bab 6 subbab 3.12). Mengembalikan daftar (nama, bobot_relatif, kontribusi_skor)
    dengan bobot_relatif = w / jumlah(w) dan kontribusi_skor = w * z / jumlah(w)."""
    jumlah_w = sum(a['w'] for a in aktif)
    return [(a['nama'], a['w'] / jumlah_w, a['w'] * a['z'] / jumlah_w) for a in aktif]

# ====================== ALAT BANTU YANG DIBERIKAN (JANGAN DIUBAH) ======================
def trap(x, a, b, c, d):
    if b <= x <= c: return 1.0
    if x < b: return 0.0 if x <= a else (x - a) / (b - a)
    return 0.0 if x >= d else (d - x) / (d - c)

def tri(x, a, b, c):
    return trap(x, a, b, b, c) if x != b else 1.0

# SPK prioritas pengiriman (Bab 6 studi kasus 4.1) sebagai contoh uji
HIMPUNAN_CONTOH = {
    'sisa_jam': {'mendesak': lambda x: trap(x, 0, 0, 6, 18), 'sedang': lambda x: tri(x, 6, 18, 30), 'longgar': lambda x: trap(x, 18, 30, 48, 48)},
    'layanan_ekspres': {'reguler': lambda x: 1 - x, 'ekspres': lambda x: x},
    'berat_kg': {'ringan': lambda x: trap(x, 0, 0, 10, 25), 'berat': lambda x: trap(x, 10, 25, 50, 50)},
}
ATURAN_CONTOH = [(f'{s}-{l}-{b}', [('sisa_jam', s), ('layanan_ekspres', l), ('berat_kg', b)], zs + zl + zb)
                 for s, zs in [('mendesak', 45), ('sedang', 15), ('longgar', 2)]
                 for l, zl in [('reguler', 0), ('ekspres', 25)] for b, zb in [('ringan', 2), ('berat', 8)]]
AMBANG_CONTOH, LABEL_CONTOH = [18, 42], ['rendah', 'sedang', 'tinggi']

def periksa_cakupan(himpunan, rentang, langkah=0.5):
    """Mencari nilai pada rentang tiap variabel yang tidak memicu satu pun term (celah cakupan). Mengembalikan {variabel: [nilai]}."""
    celah = {}
    for var, (lo, hi) in rentang.items():
        xs = np.arange(lo, hi + 1e-9, langkah)
        celah[var] = [float(x) for x in xs if max(f(x) for f in himpunan[var].values()) <= 0]
    return celah

def susun_penjelasan(skor, kategori, aktif, ambang):
    """Kalimat penjelasan otomatis dari aturan aktif (memakai kontribusi_aturan)."""
    bagian = [f'{n} (bobot {bw * 100:.0f} persen, menyumbang {ks:.1f} poin)' for n, bw, ks in kontribusi_aturan(aktif)]
    return (f'Skor {skor:.1f} masuk kategori {kategori} (ambang {", ".join(str(a) for a in ambang)}). '
            f'Aturan yang berperan: ' + '; '.join(bagian) + '.')

def catat_keputusan(log, masukan, versi_aturan, rekomendasi, keputusan_akhir=None, alasan=''):
    """Menambah satu catatan audit pada daftar log dan mengembalikan catatan itu. keputusan_akhir None berarti rekomendasi diterima."""
    catatan = {'masukan': dict(masukan), 'versi_aturan': versi_aturan, 'rekomendasi': rekomendasi,
               'keputusan_akhir': rekomendasi if keputusan_akhir is None else keputusan_akhir,
               'override': keputusan_akhir is not None and keputusan_akhir != rekomendasi, 'alasan': alasan}
    log.append(catatan); return catatan

def simpan_log(nama_file, log):
    with open(nama_file, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['masukan', 'versi_aturan', 'rekomendasi', 'keputusan_akhir', 'override', 'alasan'])
        for c in log: w.writerow([json.dumps(c['masukan'], ensure_ascii=False), c['versi_aturan'], c['rekomendasi'], c['keputusan_akhir'], c['override'], c['alasan']])
    print('tersimpan:', nama_file)

def cek(nama, fungsi, acuan, toleransi=1e-4):
    try:
        hasil = fungsi()
    except NotImplementedError:
        print(f'[ BELUM ] {nama}'); return
    except Exception as e:
        print(f'[ ERROR ] {nama}: {type(e).__name__}: {e}'); return
    if isinstance(acuan, (list, tuple, np.ndarray)) and not isinstance(acuan[0] if len(acuan) else 0, (str, tuple)):
        ok = np.allclose(np.asarray(hasil, float), np.asarray(acuan, float), atol=toleransi); tampil = np.round(np.asarray(hasil, float), 4).tolist()
    elif isinstance(acuan, (str, bool, list, tuple)):
        ok = hasil == acuan; tampil = hasil
    else:
        ok = abs(float(hasil) - acuan) <= toleransi; tampil = round(float(hasil), 4)
    print(f'[ {"LULUS " if ok else "GAGAL "}] {nama}: hasil = {tampil!r} (acuan {acuan!r})')

# ====================== PENGUJIAN MANDIRI (JANGAN DIUBAH) ======================
if __name__ == '__main__':
    print('--- Bagian A (acuan: Bab 6 subbab 3.10, 3.12-3.14)')
    cek('A1 normalisasi biaya [80,100,90]', lambda: normalisasi([80, 100, 90], 'biaya'), [1.0, 0.8, 0.8889])
    cek('A1 normalisasi manfaat [70,90,80]', lambda: normalisasi([70, 90, 80], 'manfaat'), [0.7778, 1.0, 0.8889])
    _A = [[80, 70, 5], [100, 90, 3], [90, 80, 4]]; _J = ['biaya', 'manfaat', 'biaya']
    cek('A2 skor tertimbang bobot (0.4, 0.4, 0.2)', lambda: skor_tertimbang(_A, _J, [0.4, 0.4, 0.2]), [0.8311, 0.92, 0.8611])
    cek('A2 skor tertimbang bobot (0.6, 0.2, 0.2)', lambda: skor_tertimbang(_A, _J, [0.6, 0.2, 0.2]), [0.8756, 0.88, 0.8611])
    _m = {'sisa_jam': 12, 'layanan_ekspres': 1, 'berat_kg': 30}
    cek('A3 SPK Sugeno: skor (sisa 12, ekspres, berat 30)', lambda: sugeno_orde0(HIMPUNAN_CONTOH, ATURAN_CONTOH, _m)[0], 63.0)
    cek('A3 jumlah aturan aktif', lambda: len(sugeno_orde0(HIMPUNAN_CONTOH, ATURAN_CONTOH, _m)[1]), 2)
    cek('A3 w kedua aturan aktif', lambda: sorted(a['w'] for a in sugeno_orde0(HIMPUNAN_CONTOH, ATURAN_CONTOH, _m)[1]), [0.5, 0.5])
    cek('A3 z kedua aturan aktif', lambda: sorted(a['z'] for a in sugeno_orde0(HIMPUNAN_CONTOH, ATURAN_CONTOH, _m)[1]), [48, 78])
    cek('A4 kategori skor 63', lambda: kategori_skor(63, [18, 42], ['rendah', 'sedang', 'tinggi']), 'tinggi')
    cek('A4 kategori skor 18 (batas bawah termasuk)', lambda: kategori_skor(18, [18, 42], ['rendah', 'sedang', 'tinggi']), 'sedang')
    cek('A4 kategori skor 17.99', lambda: kategori_skor(17.99, [18, 42], ['rendah', 'sedang', 'tinggi']), 'rendah')
    cek('A5 perlu ditinjau skor 44', lambda: perlu_ditinjau(44, [18, 42]), True)
    cek('A5 perlu ditinjau skor 30', lambda: perlu_ditinjau(30, [18, 42]), False)
    cek('A5 perlu ditinjau skor 22 (jarak 4 dari 18)', lambda: perlu_ditinjau(22, [18, 42]), True)
    _ak = [{'nama': 'A', 'w': 0.5, 'z': 78}, {'nama': 'B', 'w': 0.5, 'z': 48}]
    cek('A6 kontribusi (bobot relatif)', lambda: [k[1] for k in kontribusi_aturan(_ak)], [0.5, 0.5])
    cek('A6 kontribusi (poin skor)', lambda: [k[2] for k in kontribusi_aturan(_ak)], [39.0, 24.0])
    print('--- Uji jalan (setelah A1-A6 LULUS)')
    try:
        _s, _a = sugeno_orde0(HIMPUNAN_CONTOH, ATURAN_CONTOH, _m)
        print(susun_penjelasan(_s, kategori_skor(_s, AMBANG_CONTOH, LABEL_CONTOH), _a, AMBANG_CONTOH))
    except NotImplementedError:
        print('Lengkapi A1-A6 terlebih dahulu.')