"""TEMPLATE PROYEK: lengkapi bagian bertanda TODO (P1-P5).
Sistem Cerdas (AI-201), PBL Checkpoint 1 (Minggu 11): MODUL DASAR OPTIMISASI.
Bagian "ALAT BANTU YANG DIBERIKAN" jangan diubah.
Prasyarat: praktikum_w11_starter.py (Bagian A) sudah LULUS dan berada di folder yang sama.
Jalankan: python proyek_template.py
"""
import numpy as np
from praktikum_w11_starter import (jalankan_ga, jalankan_pso, crossover_biner, mutasi_flip, mutasi_bulat,
                                   order_crossover, mutasi_tukar, crossover_aritmetika, mutasi_gaussian)

# ============ 1. INSTANS MASALAH ============
# P1: Knapsack 0/1, 100 barang (data sintetis knapsack_100.csv), kapasitas = 40% total berat = 688
import csv, os
_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_DIR, 'knapsack_100.csv')) as _f:
    _baris = list(csv.DictReader(_f))
NILAI = np.array([int(b['nilai']) for b in _baris])
BERAT = np.array([int(b['berat']) for b in _baris])
N = len(NILAI)                      # 100 barang
KAPASITAS = int(0.4 * BERAT.sum())  # 0.4 * 1722 = 688
LAMBDA = 50.0                       # penalti per satuan kelebihan berat (> rasio nilai/berat tertinggi = 44)

# ============ 2. REPRESENTASI ============
def buat_individu(rng):
    """Mengembalikan satu individu acak yang sah menurut representasi Anda (biner, bulat, real, atau permutasi)."""
    return rng.integers(0, 2, N)   # vektor biner panjang 100; 1 = barang dibawa

# ============ 3. FITNESS (DIMAKSIMALKAN) ============
def fitness(ind):
    """Nilai mutu satu individu; makin besar makin baik. Masalah minimisasi: kembalikan negatif atau 1/(1+f).
    Pelanggaran kendala harus ditangani di sini (penalti) atau di operator (repair)."""
    ind = np.asarray(ind)
    nilai = int((ind * NILAI).sum())
    berat = int((ind * BERAT).sum())
    kelebihan = max(0, berat - KAPASITAS)
    return nilai - LAMBDA * kelebihan

# ============ 4. UJI FITNESS MANUAL ============
# TODO P4: minimal 3 pasangan (solusi, nilai fitness) yang nilainya Anda hitung DENGAN TANGAN:
#          satu solusi sederhana, satu solusi layak yang bagus, dan satu solusi yang melanggar kendala
def _vektor(ids):
    v = np.zeros(N, int); v[[i - 1 for i in ids]] = 1; return v

_GREEDY = [1, 2, 5, 8, 10, 11, 13, 16, 17, 18, 19, 20, 22, 24, 25, 27, 29, 32, 33, 36, 37, 39, 41, 45, 46, 48,
           50, 52, 53, 58, 59, 60, 62, 63, 64, 68, 69, 70, 72, 73, 74, 75, 76, 77, 80, 81, 85, 86, 88, 92, 95, 96, 98, 100]
UJI_MANUAL = [
    (_vektor([1, 2]), 168),          # sederhana: nilai 82+86 = 168, berat 23+12 = 35 <= 688 (layak)
    (_vektor(_GREEDY), 3826),        # layak & bagus: 54 barang rasio tertinggi, nilai 3826, berat 686 <= 688
    (np.ones(N, int), -46049),       # melanggar: nilai 5651, berat 1722, kelebihan 1034 -> 5651 - 50*1034
]

# ============ 5. ALGORITMA, OPERATOR, DAN PARAMETER ============
# TODO P5: pilih ALGORITMA ('GA' atau 'PSO') dan lengkapi konfigurasinya sesuai representasi Anda
ALGORITMA = 'GA'
def _cx(a, b, rng): return crossover_biner(a, b, rng)
def _mut(x, pm, rng): return mutasi_flip(x, pm, rng)
KONFIG_GA = dict(crossover=_cx, mutasi=_mut, ukuran=100, generasi=200, pc=0.9, pm=0.01)
KONFIG_PSO = dict(batas=None, n=20, iterasi=60, w=0.7, c1=1.5, c2=1.5, perbaiki=None)

# ============ ALAT BANTU YANG DIBERIKAN (JANGAN DIUBAH) ============
def uji_fitness_manual(toleransi=1e-6):
    if not UJI_MANUAL:
        print('[ BELUM ] UJI_MANUAL kosong'); return False
    ok = True
    for i, (sol, acuan) in enumerate(UJI_MANUAL, 1):
        try:
            hasil = fitness(sol)
        except NotImplementedError:
            print('[ BELUM ] fitness belum diisi'); return False
        lulus = abs(hasil - acuan) <= toleransi; ok = ok and lulus
        print(f'[ {"LULUS " if lulus else "GAGAL "}] uji manual {i}: fitness = {hasil:.4f} (hitungan tangan {acuan})')
    return ok

def baseline_acak(n_evaluasi, seed):
    """Pencarian acak murni dengan jumlah evaluasi fitness yang sama (pembanding wajib)."""
    rng = np.random.default_rng(seed)
    return max(fitness(buat_individu(rng)) for _ in range(n_evaluasi))

def jalankan_percobaan(n_seed=10):
    hasil, ev = [], None
    for s in range(n_seed):
        if ALGORITMA == 'GA':
            _, f, _, ev = jalankan_ga(fitness, buat_individu, seed=s, **KONFIG_GA)
        else:
            _, f, _ = jalankan_pso(fitness, maksimalkan=True, seed=s, **KONFIG_PSO)
            ev = KONFIG_PSO['n'] * (KONFIG_PSO['iterasi'] + 1)
        hasil.append(f)
    return np.array(hasil), ev

def ringkas(nama, x):
    print(f'{nama:<18} terbaik = {x.max():.3f}  terburuk = {x.min():.3f}  rata-rata = {x.mean():.3f}  simpangan baku = {x.std(ddof=1):.3f}')

if __name__ == '__main__':
    print('--- Uji fitness manual'); ok = uji_fitness_manual()
    if not ok:
        raise SystemExit('Perbaiki fitness atau UJI_MANUAL terlebih dahulu.')
    print('--- Percobaan 10 seed (seed 0-9)')
    hasil, ev = jalankan_percobaan(10)
    base = np.array([baseline_acak(ev, 100 + s) for s in range(10)])
    print(f'jumlah evaluasi fitness per percobaan = {ev}')
    ringkas(ALGORITMA, hasil); ringkas('baseline acak', base)
    print('algoritma lebih baik dari baseline pada', int((hasil > base).sum()), 'dari 10 pasangan percobaan')
