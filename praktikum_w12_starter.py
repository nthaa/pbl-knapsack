"""PRAKTIKUM MINGGU 12 - berkas STARTER (Bagian A, individu): lengkapi bagian bertanda TODO.
Aturan: AI boleh dipakai sebagai alat bantu, tetapi Anda harus dapat menjelaskan setiap baris kode yang
dikumpulkan secara lisan kepada dosen/asisten (verifikasi lisan).
Sistem Cerdas (AI-201), Praktikum Minggu 12: Alat Evaluasi dan Penyetelan Modul Optimisasi (PBL Checkpoint 2).
Bagian di luar TODO adalah alat bantu yang diberikan; jangan diubah.
Prasyarat: praktikum_w11_starter.py (Bagian A Minggu 11 sudah LULUS) berada di folder yang sama.
Jalankan: python praktikum_w12_starter.py
"""
import csv, json, os
import numpy as np
from praktikum_w11_starter import jalankan_ga, jalankan_pso, pso_update

# ====================== BAGIAN A: ALAT EVALUASI (lengkapi bagian TODO) ======================
def ringkas_statistik(nilai):
    """Ringkasan hasil banyak percobaan pada masalah MAKSIMISASI: dict dengan kunci
    'terbaik' (maks), 'terburuk' (min), 'rata' (rata-rata), 'sd' (simpangan baku sampel, pembagi n-1)."""
    x = np.asarray(nilai, float)
    return {'terbaik': float(x.max()), 'terburuk': float(x.min()), 'rata': float(x.mean()), 'sd': float(x.std(ddof=1))}

def kurva_rata_rata(riwayat_list):
    """riwayat_list: daftar riwayat fitness terbaik per generasi (semua berpanjang sama) dari beberapa seed.
    Mengembalikan larik rata-rata per generasi."""
    return np.mean(np.asarray(riwayat_list, float), axis=0)

def generasi_konvergen(riwayat, toleransi=0.0):
    """Generasi pertama (dihitung mulai 1) tempat fitness terbaik sudah mencapai nilai akhir dikurangi toleransi:
    riwayat[g-1] >= riwayat[-1] - toleransi."""
    r = np.asarray(riwayat, float)
    return int(np.argmax(r >= r[-1] - toleransi)) + 1

def w_linear(t, T, w_awal=0.9, w_akhir=0.4):
    """Bobot inersia PSO yang turun linear dari w_awal (iterasi ke-0) ke w_akhir (iterasi terakhir, t = T-1)."""
    return w_awal + (w_akhir - w_awal) * t / (T - 1)

def tuning_ofat(jalankan, nilai_parameter, n_seed=10):
    """Penyetelan satu-faktor-pada-satu-waktu. jalankan(nilai, seed) mengembalikan fitness akhir satu percobaan.
    Untuk tiap nilai parameter, jalankan n_seed percobaan (seed 0 sampai n_seed-1).
    Mengembalikan daftar (nilai, ringkasan) dengan ringkasan dari ringkas_statistik."""
    hasil = []
    for nilai in nilai_parameter:
        fitness_akhir = [jalankan(nilai, seed) for seed in range(n_seed)]
        hasil.append((nilai, ringkas_statistik(fitness_akhir)))
    return hasil

# ====================== ALAT BANTU YANG DIBERIKAN (JANGAN DIUBAH) ======================
def jalankan_pso_w_menurun(f, batas, jadwal_w, n=20, iterasi=60, c1=1.5, c2=1.5, perbaiki=None, maksimalkan=False, seed=0):
    """PSO dengan bobot inersia yang dapat berubah: jadwal_w(t, T) mengembalikan w pada iterasi t."""
    rng = np.random.default_rng(seed); batas = np.asarray(batas, float); lo, hi = batas[:, 0], batas[:, 1]
    tanda = -1.0 if maksimalkan else 1.0
    x = rng.uniform(lo, hi, (n, len(lo))); v = np.zeros_like(x)
    if perbaiki: x = np.array([perbaiki(i) for i in x])
    fp = np.array([tanda * f(i) for i in x]); pb = x.copy(); g = pb[np.argmin(fp)].copy(); riwayat = []
    for t in range(iterasi):
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        x, v = pso_update(x, v, pb, g, jadwal_w(t, iterasi), c1, c2, r1, r2)
        x = np.clip(x, lo, hi)
        if perbaiki: x = np.array([perbaiki(i) for i in x])
        fn = np.array([tanda * f(i) for i in x]); m = fn < fp
        pb[m] = x[m]; fp[m] = fn[m]; g = pb[np.argmin(fp)].copy(); riwayat.append(float(tanda * fp.min()))
    return g, float(tanda * fp.min()), riwayat

def terbaik_dari_restart(jalankan, n_restart, seed_awal=0):
    """Menjalankan jalankan(seed) sebanyak n_restart dengan seed berurutan dan mengembalikan hasil terbaik (maksimisasi)."""
    return max(jalankan(seed_awal + i) for i in range(n_restart))

def simpan_csv(nama_file, header, baris):
    with open(nama_file, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(baris)
    print('tersimpan:', nama_file)

def simpan_json(nama_file, objek):
    with open(nama_file, 'w', encoding='utf-8') as f:
        json.dump(objek, f, indent=2, ensure_ascii=False, default=float)
    print('tersimpan:', nama_file)

def simpan_kurva(nama_file, kurva, judul='Kurva konvergensi (rata-rata semua seed)'):
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib tidak tersedia; kurva disimpan sebagai CSV saja'); return
    plt.figure(figsize=(5.5, 3.8)); plt.plot(range(1, len(kurva) + 1), kurva); plt.xlabel('generasi atau iterasi')
    plt.ylabel('fitness terbaik'); plt.title(judul); plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig(nama_file, dpi=120); plt.close()
    print('tersimpan:', nama_file)

def cek(nama, fungsi, acuan, toleransi=1e-6):
    try:
        hasil = fungsi()
    except NotImplementedError:
        print(f'[ BELUM ] {nama}'); return
    except Exception as e:
        print(f'[ ERROR ] {nama}: {type(e).__name__}: {e}'); return
    if isinstance(acuan, (list, tuple, np.ndarray)):
        ok = np.allclose(np.asarray(hasil, float), np.asarray(acuan, float), atol=toleransi); tampil = np.round(np.asarray(hasil, float), 4).tolist()
    else:
        ok = abs(float(hasil) - acuan) <= toleransi; tampil = round(float(hasil), 4)
    print(f'[ {"LULUS " if ok else "GAGAL "}] {nama}: hasil = {tampil} (acuan {acuan if not isinstance(acuan, np.ndarray) else acuan.tolist()})')

# ====================== PENGUJIAN MANDIRI (JANGAN DIUBAH) ======================
if __name__ == '__main__':
    print('--- Bagian A (data uji tetap)')
    cek('A1 ringkas_statistik: terbaik', lambda: ringkas_statistik([374, 372, 374, 370])['terbaik'], 374)
    cek('A1 ringkas_statistik: terburuk', lambda: ringkas_statistik([374, 372, 374, 370])['terburuk'], 370)
    cek('A1 ringkas_statistik: rata', lambda: ringkas_statistik([374, 372, 374, 370])['rata'], 372.5)
    cek('A1 ringkas_statistik: sd sampel', lambda: ringkas_statistik([374, 372, 374, 370])['sd'], 1.914854, 1e-5)
    cek('A2 kurva_rata_rata', lambda: kurva_rata_rata([[1, 2, 3], [3, 4, 5]]), [2, 3, 4])
    cek('A3 generasi_konvergen (toleransi 0)', lambda: generasi_konvergen([10, 12, 15, 15, 15], 0), 3)
    cek('A3 generasi_konvergen (toleransi 3)', lambda: generasi_konvergen([10, 12, 15, 15, 15], 3), 2)
    cek('A4 w_linear iterasi 0', lambda: w_linear(0, 5), 0.9)
    cek('A4 w_linear iterasi 2 dari 5', lambda: w_linear(2, 5), 0.65)
    cek('A4 w_linear iterasi terakhir', lambda: w_linear(4, 5), 0.4)
    cek('A5 tuning_ofat (rata-rata per nilai)', lambda: [r[1]['rata'] for r in tuning_ofat(lambda p, s: p * 10 + s, [1, 2], 3)], [11.0, 21.0])
    cek('A5 tuning_ofat (nilai parameter dikembalikan)', lambda: [r[0] for r in tuning_ofat(lambda p, s: p * 10 + s, [1, 2], 3)], [1, 2])
    print('--- Uji jalan (setelah A1-A5 LULUS)')
    cek('PSO dengan w menurun: minimalkan (x-3)^2, posisi ~ 3',
        lambda: jalankan_pso_w_menurun(lambda p: (p[0] - 3) ** 2, [[-10, 10]], w_linear, seed=2)[0][0], 3.0, 0.01)