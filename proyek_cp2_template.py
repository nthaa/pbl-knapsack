"""TEMPLAT PROYEK KELOMPOK Checkpoint 2: lengkapi bagian bertanda TODO (P6-P8).
Sistem Cerdas (AI-201), PBL Checkpoint 2 (Minggu 12): MODUL OPTIMISASI LENGKAP kelompok.
Bagian "ALAT BANTU YANG DIBERIKAN" jangan diubah.
Prasyarat: proyek_template.py (Checkpoint 1 terisi), praktikum_w11_starter.py, praktikum_w12_starter.py berada di folder yang sama.
Jalankan: python proyek_cp2_template.py
Keluaran: hasil_tuning.csv, hasil_10seed.csv, kurva_konvergensi.csv (dan .png bila matplotlib ada), hasil_cp2.json
"""
import numpy as np
from praktikum_w12_starter import (ringkas_statistik, kurva_rata_rata, generasi_konvergen, w_linear, tuning_ofat,
                     jalankan_pso_w_menurun, terbaik_dari_restart, simpan_csv, simpan_json, simpan_kurva)
from praktikum_w11_starter import jalankan_ga, jalankan_pso
from proyek_template import fitness, buat_individu, ALGORITMA, KONFIG_GA, KONFIG_PSO, baseline_acak

# ============ 1. PEMBANDING YANG DAPAT DIVERIFIKASI ============
def pembanding():
    """Mengembalikan (nama, nilai_fitness) dari metode yang dapat diverifikasi: brute force pada instans kecil,
    solusi analitik, pemrograman dinamis, atau heuristik sederhana (greedy). Kembalikan None bila benar-benar tidak ada."""
    # P6: pemrograman dinamis 0/1 knapsack (optimum eksak); best[c] = nilai maksimum dengan kapasitas c
    from proyek_template import NILAI, BERAT, KAPASITAS
    best = np.zeros(KAPASITAS + 1, dtype=int)
    for v, w in zip(NILAI, BERAT):
        best[w:] = np.maximum(best[w:], best[:KAPASITAS + 1 - w] + v)
    return 'Pemrograman dinamis (optimum eksak)', float(best[KAPASITAS])

# ============ 2. RANCANGAN PENYETELAN (satu-faktor-pada-satu-waktu) ============
# TODO P7: pilih minimal satu parameter dan daftar nilai yang diuji, mis. {'pm': [0.01, 0.05, 0.2]} pada GA
#          atau {'w': [0.4, 0.7, 0.9]} pada PSO. Nama kunci harus sama dengan argumen jalankan_ga atau jalankan_pso.
GRID_TUNING = {'pm': [0.003, 0.005, 0.01, 0.02, 0.05, 0.2], 'ukuran': [50, 100, 200], 'generasi': [100, 200, 400], 'k': [2, 3, 5, 7]}

# ============ 3. KONFIGURASI FINAL (setelah melihat hasil_tuning.csv) ============
# TODO P8: tuliskan parameter numerik yang menimpa konfigurasi CP1 (mis. {'pm': 0.02, 'ukuran': 80}); boleh kosong bila tidak berubah.
#          Jelaskan pemilihannya pada laporan (bagian 4 Templat Laporan).
KONFIGURASI_FINAL = {'k': 3}

# ============ ALAT BANTU YANG DIBERIKAN (JANGAN DIUBAH) ============
def basis_konfig():
    return dict(KONFIG_GA) if ALGORITMA == 'GA' else dict(KONFIG_PSO)

def jalankan_satu(konfig, seed):
    """Satu percobaan: mengembalikan (fitness_akhir, riwayat_terbaik, jumlah_evaluasi)."""
    konfig = dict(konfig)
    if ALGORITMA == 'GA':
        _, f, riw, ev = jalankan_ga(fitness, buat_individu, seed=seed, **konfig)
        return f, riw, ev
    w_menurun = konfig.pop('w_menurun', False)
    if w_menurun:
        konfig.pop('w', None)
        _, f, riw = jalankan_pso_w_menurun(fitness, jadwal_w=w_linear, maksimalkan=True, seed=seed, **konfig)
    else:
        _, f, riw = jalankan_pso(fitness, maksimalkan=True, seed=seed, **konfig)
    return f, riw, konfig['n'] * (konfig['iterasi'] + 1)

def eksperimen_tuning(n_seed=10):
    baris = []
    for nama, daftar in GRID_TUNING.items():
        hasil = tuning_ofat(lambda v, s: jalankan_satu({**basis_konfig(), nama: v}, s)[0], daftar, n_seed)
        for v, r in hasil:
            ev = jalankan_satu({**basis_konfig(), nama: v}, 0)[2]
            baris.append([nama, v, ev, r['terbaik'], r['terburuk'], round(r['rata'], 3), round(r['sd'], 3)])
            print(f'  {nama} = {v}: evaluasi {ev}, terbaik {r["terbaik"]:.3f}, terburuk {r["terburuk"]:.3f}, rata-rata {r["rata"]:.3f}, sd {r["sd"]:.3f}')
    if baris:
        simpan_csv('hasil_tuning.csv', ['parameter', 'nilai', 'evaluasi', 'terbaik', 'terburuk', 'rata', 'sd'], baris)

def eksperimen_akhir(n_seed=10):
    konfig = {**basis_konfig(), **KONFIGURASI_FINAL}
    hasil, riwayat, ev = [], [], None
    for s in range(n_seed):
        f, riw, ev = jalankan_satu(konfig, s); hasil.append(f); riwayat.append(riw)
    base = [baseline_acak(ev, 100 + s) for s in range(n_seed)]
    r, rb = ringkas_statistik(hasil), ringkas_statistik(base); kurva = kurva_rata_rata(riwayat)
    gen = [generasi_konvergen(x) for x in riwayat]
    print(f'jumlah evaluasi per percobaan = {ev}')
    print(f'{ALGORITMA:<14} terbaik {r["terbaik"]:.3f}  terburuk {r["terburuk"]:.3f}  rata-rata {r["rata"]:.3f}  sd {r["sd"]:.3f}')
    print(f'{"baseline acak":<14} terbaik {rb["terbaik"]:.3f}  terburuk {rb["terburuk"]:.3f}  rata-rata {rb["rata"]:.3f}  sd {rb["sd"]:.3f}')
    print(f'generasi atau iterasi konvergen: rata-rata {np.mean(gen):.1f} (terkecil {min(gen)}, terbesar {max(gen)})')
    ringkasan = {'algoritma': ALGORITMA, 'konfigurasi_final': KONFIGURASI_FINAL, 'evaluasi_per_percobaan': ev, 'algoritma_stat': r, 'baseline_stat': rb,
                 'generasi_konvergen_rata': float(np.mean(gen)), 'hasil_per_seed': hasil}
    try:
        nama, nilai = pembanding()
        mencapai = sum(1 for x in hasil if x >= nilai - 1e-9)
        selisih = (nilai - r['rata']) / abs(nilai) * 100
        print(f'pembanding ({nama}) = {nilai:.3f}; percobaan yang mencapai pembanding: {mencapai} dari {n_seed}; selisih rata-rata {selisih:.2f} persen')
        ringkasan['pembanding'] = {'nama': nama, 'nilai': nilai, 'mencapai': mencapai, 'selisih_persen': selisih}
    except NotImplementedError:
        print('[ BELUM ] pembanding() belum diisi')
    simpan_csv('hasil_10seed.csv', ['seed', 'fitness_akhir', 'baseline_acak'], [[s, hasil[s], base[s]] for s in range(n_seed)])
    simpan_csv('kurva_konvergensi.csv', ['generasi', 'fitness_terbaik_rata2'], [[i + 1, float(v)] for i, v in enumerate(kurva)])
    simpan_kurva('kurva_konvergensi.png', kurva)
    simpan_json('hasil_cp2.json', ringkasan)

if __name__ == '__main__':
    print('--- Penyetelan satu-faktor-pada-satu-waktu (10 seed per nilai)')
    if GRID_TUNING: eksperimen_tuning()
    else: print('[ BELUM ] GRID_TUNING kosong (TODO P7)')
    print('--- Percobaan akhir dengan konfigurasi final')
    eksperimen_akhir()