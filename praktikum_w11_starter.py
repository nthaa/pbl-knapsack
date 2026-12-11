"""PRAKTIKUM MINGGU 11 - berkas STARTER (Bagian A, dikerjakan individu): lengkapi bagian bertanda TODO.
Aturan: AI boleh dipakai sebagai alat bantu, tetapi Anda harus dapat menjelaskan setiap baris kode
yang dikumpulkan secara lisan kepada dosen/asisten (verifikasi lisan).
Sistem Cerdas (AI-201), Praktikum Minggu 11: Inti Algoritma Genetika dan PSO (PBL Checkpoint 1).
Bagian di luar TODO adalah alat bantu yang diberikan; jangan diubah. Setelah A1-A5 LULUS, berkas ini
diimpor oleh proyek kelompok (proyek_template.py): from praktikum_w11_starter import *
Jalankan: python praktikum_w11_starter.py
"""
import numpy as np

# ====================== BAGIAN A: INTI OPTIMISASI (lengkapi bagian TODO) ======================
def seleksi_roulette(fit, acak):
    """Roulette wheel. fit = larik fitness (positif); acak = larik bilangan acak di [0, 1).
    Mengembalikan larik indeks (mulai dari 0) kromosom terpilih, satu untuk tiap bilangan acak."""
    # TODO A1: hitung peluang = fit / jumlah(fit), peluang kumulatif (np.cumsum), lalu petakan tiap
    #          bilangan acak ke indeks pertama yang kumulatifnya >= bilangan acak (np.searchsorted)
    fit = np.asarray(fit, float)
    peluang = fit / fit.sum()                         
    kumulatif = np.cumsum(peluang)                   
    idx = np.searchsorted(kumulatif, np.asarray(acak, float), side='left')   
    return np.minimum(idx, len(fit) - 1)              

def seleksi_turnamen(fit, kandidat):
    """Tournament. kandidat = larik indeks peserta turnamen. Mengembalikan indeks peserta dengan fitness terbesar."""
    # TODO A2: kembalikan indeks (anggota kandidat) yang fitness-nya paling besar
    fit = np.asarray(fit, float)
    kandidat = np.asarray(kandidat)
    return int(kandidat[np.argmax(fit[kandidat])])    

def crossover_satu_titik(p1, p2, k):
    """Crossover satu titik pada titik potong k (gen 0..k-1 tetap). Mengembalikan (anak1, anak2) berupa larik NumPy."""
    # TODO A3: anak1 = p1[:k] + p2[k:], anak2 = p2[:k] + p1[k:] (np.concatenate)
    p1, p2 = np.asarray(p1), np.asarray(p2)
    anak1 = np.concatenate([p1[:k], p2[k:]])          
    anak2 = np.concatenate([p2[:k], p1[k:]])          
    return anak1, anak2

def mutasi_flip(ind, pm, rng):
    """Mutasi flip bit: tiap gen dibalik (0 menjadi 1, 1 menjadi 0) dengan probabilitas pm. Tidak mengubah ind asli."""
    # TODO A4: salin ind, buat topeng acak rng.random(len(ind)) < pm, balik gen pada topeng
    ind = np.array(ind).copy()                        
    topeng = rng.random(len(ind)) < pm                
    ind[topeng] = 1 - ind[topeng]                     
    return ind

def pso_update(x, v, pb, g, w, c1, c2, r1, r2):
    """Satu langkah update PSO (vektor). Mengembalikan (x_baru, v_baru)."""
    # TODO A5: v_baru = w*v + c1*r1*(pb - x) + c2*r2*(g - x); x_baru = x + v_baru
    v_baru = w * v + c1 * r1 * (pb - x) + c2 * r2 * (g - x)  
    x_baru = x + v_baru                                       
    return x_baru, v_baru

# ====================== ALAT BANTU YANG DIBERIKAN (JANGAN DIUBAH) ======================
def crossover_biner(p1, p2, rng):
    """Pembungkus crossover satu titik (biner atau bilangan bulat): memilih titik potong acak, mengembalikan satu anak."""
    return crossover_satu_titik(p1, p2, int(rng.integers(1, len(p1))))[0]

def mutasi_bulat(nilai_maks):
    """Mutasi bilangan bulat: tiap gen diganti nilai acak 0..nilai_maks dengan probabilitas pm."""
    def f(ind, pm, rng):
        ind = np.array(ind).copy(); m = rng.random(len(ind)) < pm
        ind[m] = rng.integers(0, nilai_maks + 1, m.sum()); return ind
    return f

def order_crossover(p1, p2, rng):
    """Order crossover (OX) untuk permutasi; mengembalikan satu anak."""
    n = len(p1); i, j = sorted(rng.choice(n, 2, replace=False))
    anak = [-1] * n; anak[i:j+1] = p1[i:j+1]
    sisa = [g for g in np.roll(p2, -(j+1)) if g not in anak]
    for k, g in zip([(j+1+m) % n for m in range(len(sisa))], sisa):
        anak[k] = g
    return np.array(anak)

def mutasi_tukar(ind, pm, rng):
    """Mutasi tukar dua posisi (permutasi), dengan probabilitas pm per individu."""
    ind = np.array(ind).copy()
    if rng.random() < pm:
        a, b = rng.choice(len(ind), 2, replace=False); ind[a], ind[b] = ind[b], ind[a]
    return ind

def crossover_aritmetika(p1, p2, rng):
    """Crossover aritmetika (real): anak = a*p1 + (1-a)*p2 dengan a acak di [0, 1]."""
    a = rng.random(); return a * np.asarray(p1, float) + (1 - a) * np.asarray(p2, float)

def mutasi_gaussian(sigma, batas=None):
    """Mutasi Gaussian (real): tiap gen ditambah N(0, sigma) dengan probabilitas pm; dipotong ke batas (n, 2) bila ada."""
    def f(ind, pm, rng):
        ind = np.array(ind, float).copy(); m = rng.random(len(ind)) < pm
        ind[m] += rng.normal(0, sigma, m.sum())
        if batas is not None: ind = np.clip(ind, np.asarray(batas)[:, 0], np.asarray(batas)[:, 1])
        return ind
    return f

def jalankan_ga(fitness, buat_individu, crossover, mutasi, ukuran=30, generasi=50, pc=0.9, pm=0.05, k=2, elit=1, seed=0):
    """GA generik (fitness DIMAKSIMALKAN). pm: per gen (biner/bulat/real) atau per individu (permutasi).
    Mengembalikan (individu_terbaik, fitness_terbaik, riwayat_terbaik_per_generasi, jumlah_evaluasi)."""
    rng = np.random.default_rng(seed)
    pop = [buat_individu(rng) for _ in range(ukuran)]
    riwayat, evaluasi = [], 0
    for g in range(generasi):
        fit = np.array([fitness(i) for i in pop], float); evaluasi += ukuran
        urut = np.argsort(-fit); riwayat.append(float(fit[urut[0]]))
        baru = [np.array(pop[i]).copy() for i in urut[:elit]]
        while len(baru) < ukuran:
            ortu = [pop[seleksi_turnamen(fit, rng.choice(ukuran, k, replace=False))] for _ in range(2)]
            anak = crossover(ortu[0], ortu[1], rng) if rng.random() < pc else np.array(ortu[0]).copy()
            baru.append(mutasi(anak, pm, rng))
        pop = baru
    fit = np.array([fitness(i) for i in pop], float); evaluasi += ukuran; b = int(np.argmax(fit))
    riwayat.append(float(fit[b]))
    return pop[b], float(fit[b]), riwayat, evaluasi

def jalankan_pso(f, batas, n=20, iterasi=60, w=0.7, c1=1.5, c2=1.5, perbaiki=None, maksimalkan=False, seed=0):
    """PSO generik. batas = larik (dim, 2). perbaiki(x) opsional (mis. normalisasi). Mengembalikan (posisi, nilai, riwayat)."""
    rng = np.random.default_rng(seed); batas = np.asarray(batas, float); lo, hi = batas[:, 0], batas[:, 1]
    tanda = -1.0 if maksimalkan else 1.0
    x = rng.uniform(lo, hi, (n, len(lo))); v = np.zeros_like(x)
    if perbaiki: x = np.array([perbaiki(i) for i in x])
    fp = np.array([tanda * f(i) for i in x]); pb = x.copy(); g = pb[np.argmin(fp)].copy(); riwayat = []
    for t in range(iterasi):
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        x, v = pso_update(x, v, pb, g, w, c1, c2, r1, r2)
        x = np.clip(x, lo, hi)
        if perbaiki: x = np.array([perbaiki(i) for i in x])
        fn = np.array([tanda * f(i) for i in x]); m = fn < fp
        pb[m] = x[m]; fp[m] = fn[m]; g = pb[np.argmin(fp)].copy(); riwayat.append(float(tanda * fp.min()))
    return g, float(tanda * fp.min()), riwayat

def cek(nama, fungsi, acuan, toleransi=0.01):
    try:
        hasil = fungsi()
    except NotImplementedError:
        print(f'[ BELUM ] {nama}'); return
    except Exception as e:
        print(f'[ ERROR ] {nama}: {type(e).__name__}: {e}'); return
    if isinstance(acuan, (list, tuple, np.ndarray)):
        ok = np.allclose(np.asarray(hasil, float), np.asarray(acuan, float), atol=toleransi); tampil = np.round(np.asarray(hasil, float), 3).tolist()
    else:
        ok = abs(float(hasil) - acuan) <= toleransi; tampil = round(float(hasil), 3)
    print(f'[ {"LULUS " if ok else "GAGAL "}] {nama}: hasil = {tampil} (acuan {acuan if not isinstance(acuan, np.ndarray) else acuan.tolist()})')

# ====================== PENGUJIAN MANDIRI (JANGAN DIUBAH) ======================
if __name__ == '__main__':
    print('--- Bagian A (acuan: contoh manual Bab 5 subbab 3.11 dan 3.15)')
    cek('A1 roulette (indeks terpilih)', lambda: seleksi_roulette([169, 576, 64, 361], [0.30, 0.90, 0.55, 0.05]), [1, 3, 1, 0], 0)
    cek('A2 tournament', lambda: seleksi_turnamen([5, 9, 3, 7], [0, 2]), 0, 0)
    cek('A2 tournament (3 peserta)', lambda: seleksi_turnamen([5, 9, 3, 7], [2, 3, 1]), 1, 0)
    cek('A3 crossover anak 1 (k=2)', lambda: crossover_satu_titik([1, 1, 0, 0, 0], [1, 0, 0, 1, 1], 2)[0], [1, 1, 0, 1, 1], 0)
    cek('A3 crossover anak 2 (k=2)', lambda: crossover_satu_titik([1, 1, 0, 0, 0], [1, 0, 0, 1, 1], 2)[1], [1, 0, 0, 0, 0], 0)
    cek('A4 mutasi pm=1 (komplemen)', lambda: mutasi_flip([1, 0, 1, 1, 0], 1.0, np.random.default_rng(0)), [0, 1, 0, 0, 1], 0)
    cek('A4 mutasi pm=0 (tetap)', lambda: mutasi_flip([1, 0, 1, 1, 0], 0.0, np.random.default_rng(0)), [1, 0, 1, 1, 0], 0)
    _x = np.array([4., -3., 2.]); _v = np.array([1., -1., 0.5])
    cek('A5 PSO posisi baru', lambda: pso_update(_x, _v, _x.copy(), 2.0, 0.7, 1.5, 1.5, np.array([.4, .6, .2]), np.array([.5, .3, .8]))[0], [3.2, -1.45, 2.35], 1e-6)
    cek('A5 PSO kecepatan baru', lambda: pso_update(_x, _v, _x.copy(), 2.0, 0.7, 1.5, 1.5, np.array([.4, .6, .2]), np.array([.5, .3, .8]))[1], [-0.8, 1.55, 0.35], 1e-6)
    print('--- Uji jalan (setelah A1-A5 LULUS)')
    def _ga():
        f = lambda b: int(''.join(map(str, b)), 2) ** 2
        return jalankan_ga(f, lambda r: r.integers(0, 2, 5), crossover_biner, mutasi_flip, ukuran=20, generasi=20, seed=1)[1]
    cek('GA: maksimalkan x^2 (5 bit), terbaik = 961', _ga, 961, 0)
    cek('PSO: minimalkan (x-3)^2, posisi ~ 3', lambda: jalankan_pso(lambda p: (p[0] - 3) ** 2, [[-10, 10]], seed=2)[0][0], 3.0, 0.01)
