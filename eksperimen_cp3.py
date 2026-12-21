"""Eksperimen tambahan Checkpoint 3 (Pola B): pembanding dan uji sensitivitas rentang pengali.
Tidak menggantikan proyek_cp3_template.py; hanya menghitung Tabel 3 (pembanding) dan sensitivitas pengali.
Jalankan: python eksperimen_cp3.py   (butuh proyek_cp3_template.py dan berkas lain pada folder yang sama)
Keluaran: sensitivitas_pengali.csv, hasil_cp3_eksperimen.json
"""
import csv, json
import numpy as np
import proyek_cp3_template as c
from praktikum_w11_starter import jalankan_ga
from proyek_cp2_template import basis_konfig, KONFIGURASI_FINAL
from proyek_template import buat_individu

SEED_GA = range(10)            # seed GA 0-9 (sama dengan jalankan_pipeline)
SEED_ACAK = range(100, 110)    # seed baseline acak 100-109 (sama dengan Checkpoint 1)

def dp_optimum(nilai, berat, kapasitas):
    """Pemrograman dinamis 0/1 knapsack dengan penelusuran balik. Mengembalikan (nilai optimum, vektor biner)."""
    n = len(nilai); tabel = np.zeros((n + 1, kapasitas + 1))
    for i in range(1, n + 1):
        w, v = int(berat[i - 1]), nilai[i - 1]
        tabel[i] = tabel[i - 1]
        if w <= kapasitas:
            tabel[i, w:] = np.maximum(tabel[i - 1, w:], tabel[i - 1, :kapasitas + 1 - w] + v)
    x = np.zeros(n, int); k = kapasitas
    for i in range(n, 0, -1):
        if tabel[i, k] != tabel[i - 1, k]:
            x[i - 1] = 1; k -= int(berat[i - 1])
    return float(tabel[n, kapasitas]), x

def ringkas(a):
    a = np.asarray(a, float)
    return {'terbaik': float(a.max()), 'terburuk': float(a.min()), 'rata': float(a.mean()), 'sd': float(a.std(ddof=1))}

def ciri(x):
    """Ciri satu solusi: nilai asli, nilai efektif, berat, layak, rata-rata skor barang terpilih."""
    x = np.asarray(x)
    return {'nilai_asli': float((x * c.NILAI_ASLI).sum()), 'nilai_efektif': float((x * c.NILAI_EFEKTIF).sum()),
            'berat': int((x * c.BERAT_INT).sum()), 'layak': bool((x * c.BERAT_INT).sum() <= c.KAPASITAS_INT),
            'jumlah_barang': int(x.sum()), 'rata_skor_terpilih': float(c.SKOR_BARANG[x == 1].mean())}

if __name__ == '__main__':
    konfig = {**basis_konfig(), **KONFIGURASI_FINAL}
    hasil = {'kapasitas': c.KAPASITAS_INT, 'lambda_integrasi': c.LAMBDA_INT, 'lambda_asli': c.LAMBDA_ASLI,
             'pengali': [c.PENGALI_MIN, c.PENGALI_MAX], 'rata_skor_semua_barang': float(c.SKOR_BARANG.mean())}

    # 1. GA terintegrasi (nilai efektif), GA tanpa SPK (nilai asli), baseline acak (nilai efektif, evaluasi sama)
    sol_spk, f_spk = [], []
    for s in SEED_GA:
        ind, f, _, ev = jalankan_ga(c.fitness_integrasi, buat_individu, seed=s, **konfig); sol_spk.append(ind); f_spk.append(f)
    sol_tan, f_tan = [], []
    for s in SEED_GA:
        ind, f, _, _ = jalankan_ga(c.fitness_tanpa_spk, buat_individu, seed=s, **konfig); sol_tan.append(ind); f_tan.append(f)
    f_acak = []
    for s in SEED_ACAK:
        rng = np.random.default_rng(s); f_acak.append(max(c.fitness_integrasi(buat_individu(rng)) for _ in range(ev)))
    hasil['evaluasi_per_jalan'] = int(ev)
    hasil['ga_spk_efektif'] = ringkas(f_spk); hasil['acak_efektif'] = ringkas(f_acak); hasil['ga_tanpa_spk_asli'] = ringkas(f_tan)
    hasil['fitness_ga_spk_per_seed'] = [float(v) for v in f_spk]
    hasil['fitness_ga_tanpa_spk_per_seed'] = [float(v) for v in f_tan]
    hasil['ga_spk_semua_layak'] = all(ciri(x)['layak'] for x in sol_spk)
    hasil['ga_tanpa_spk_semua_layak'] = all(ciri(x)['layak'] for x in sol_tan)
    hasil['ga_spk_nilai_asli_per_seed'] = [ciri(x)['nilai_asli'] for x in sol_spk]

    # 2. Optimum eksak (pemrograman dinamis)
    opt_ef, x_ef = dp_optimum(c.NILAI_EFEKTIF, c.BERAT_INT, c.KAPASITAS_INT)
    opt_as, x_as = dp_optimum(c.NILAI_ASLI, c.BERAT_INT, c.KAPASITAS_INT)
    hasil['dp_efektif'] = opt_ef; hasil['dp_asli'] = opt_as
    hasil['selisih_terbaik_persen'] = 100 * (opt_ef - max(f_spk)) / opt_ef
    hasil['selisih_rata_persen'] = 100 * (opt_ef - np.mean(f_spk)) / opt_ef
    hasil['selisih_tanpa_spk_terbaik_persen'] = 100 * (opt_as - max(f_tan)) / opt_as
    hasil['selisih_tanpa_spk_rata_persen'] = 100 * (opt_as - np.mean(f_tan)) / opt_as

    # 3. Pergeseran pilihan barang: solusi terbaik GA-SPK vs terbaik GA tanpa SPK
    b_spk = sol_spk[int(np.argmax(f_spk))]; b_tan = sol_tan[int(np.argmax(f_tan))]
    masuk = [int(i) + 1 for i in np.where((b_spk == 1) & (b_tan == 0))[0]]
    keluar = [int(i) + 1 for i in np.where((b_spk == 0) & (b_tan == 1))[0]]
    hasil['pergeseran'] = {'terbaik_ga_spk': ciri(b_spk), 'terbaik_ga_tanpa_spk': ciri(b_tan), 'masuk': masuk, 'keluar': keluar,
                           'skor_masuk': [float(c.SKOR_BARANG[i - 1]) for i in masuk], 'skor_keluar': [float(c.SKOR_BARANG[i - 1]) for i in keluar]}
    hasil['dp_pilihan'] = {'efektif': ciri(x_ef), 'asli': ciri(x_as), 'barang_berbeda': int((x_ef != x_as).sum())}
    def _rinci(idx):
        return [{'id': int(i) + 1, 'nilai': float(c.NILAI_ASLI[i]), 'berat': int(c.BERAT_INT[i]), 'skor': round(float(c.SKOR_BARANG[i]), 2),
                 'pengali': round(float(c.pengali_dari_skor(c.SKOR_BARANG[i])), 3)} for i in idx]
    hasil['dp_pergeseran'] = {'masuk': _rinci(np.where((x_ef == 1) & (x_as == 0))[0]), 'keluar': _rinci(np.where((x_ef == 0) & (x_as == 1))[0])}

    # 4. Sensitivitas rentang pengali (pemrograman dinamis, jadi deterministik)
    baris = []
    for pmin, pmax in [(1.0, 1.0), (0.8, 1.2), (0.6, 1.2), (0.4, 1.6), (0.2, 1.8)]:
        nilai_ef = c.NILAI_ASLI * c.pengali_dari_skor(c.SKOR_BARANG, pmin, pmax)
        _, x = dp_optimum(nilai_ef, c.BERAT_INT, c.KAPASITAS_INT)
        ck = ciri(x)
        baris.append([pmin, pmax, int((x != x_as).sum()), int(((x == 1) & (x_as == 0)).sum()), int(((x == 0) & (x_as == 1)).sum()),
                      ck['nilai_asli'], round(100 * (opt_as - ck['nilai_asli']) / opt_as, 2), round(ck['rata_skor_terpilih'], 2)])
    with open('sensitivitas_pengali.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['pengali_min', 'pengali_maks', 'barang_berbeda', 'masuk', 'keluar', 'nilai_asli', 'turun_persen', 'rata_skor_terpilih'])
        w.writerows(baris)
    hasil['sensitivitas'] = [dict(zip(['pmin', 'pmax', 'berbeda', 'masuk', 'keluar', 'nilai_asli', 'turun_persen', 'rata_skor'], b)) for b in baris]
    with open('hasil_cp3_eksperimen.json', 'w', encoding='utf-8') as f: json.dump(hasil, f, indent=2, ensure_ascii=False)

    print(f"GA terintegrasi (nilai efektif): terbaik {hasil['ga_spk_efektif']['terbaik']:.3f}, terburuk {hasil['ga_spk_efektif']['terburuk']:.3f}, rata {hasil['ga_spk_efektif']['rata']:.3f}, sd {hasil['ga_spk_efektif']['sd']:.3f}  (DP {opt_ef:.3f})")
    print(f"Baseline acak (nilai efektif, {ev} evaluasi): terbaik {hasil['acak_efektif']['terbaik']:.3f}, terburuk {hasil['acak_efektif']['terburuk']:.3f}, rata {hasil['acak_efektif']['rata']:.3f}, sd {hasil['acak_efektif']['sd']:.3f}")
    print(f"GA tanpa SPK (nilai asli): terbaik {hasil['ga_tanpa_spk_asli']['terbaik']:.1f}, terburuk {hasil['ga_tanpa_spk_asli']['terburuk']:.1f}, rata {hasil['ga_tanpa_spk_asli']['rata']:.3f}, sd {hasil['ga_tanpa_spk_asli']['sd']:.3f}  (DP {opt_as:.0f})")
    print(f"Selisih terhadap DP: terbaik {hasil['selisih_terbaik_persen']:.2f} persen, rata-rata {hasil['selisih_rata_persen']:.2f} persen; tanpa SPK {hasil['selisih_tanpa_spk_terbaik_persen']:.2f} / {hasil['selisih_tanpa_spk_rata_persen']:.2f} persen")
    print('Semua solusi layak:', hasil['ga_spk_semua_layak'], hasil['ga_tanpa_spk_semua_layak'])
    p = hasil['pergeseran']
    print('Terbaik GA-SPK :', p['terbaik_ga_spk']); print('Terbaik tanpa  :', p['terbaik_ga_tanpa_spk'])
    print('masuk', p['masuk'], [round(v, 1) for v in p['skor_masuk']], 'keluar', p['keluar'], [round(v, 1) for v in p['skor_keluar']])
    print('DP pilihan:', hasil['dp_pilihan'])
    for k in ('masuk', 'keluar'):
        print('DP', k, hasil['dp_pergeseran'][k])
    print('Sensitivitas pengali (min, maks, berbeda, masuk, keluar, nilai asli, turun %, rata skor):')
    for b in baris: print('  ', b)
