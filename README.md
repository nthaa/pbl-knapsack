# PBL Sistem Cerdas (AI-201): Pemilihan Barang (Knapsack 0/1)

Sistem pendukung keputusan tiga lapisan untuk memilih barang. Status saat ini: **Lapisan 1 (optimisasi, GA biner)** selesai pada Checkpoint 1 dan 2, dan **Lapisan 2 (SPK fuzzy Sugeno) terintegrasi dengan Pola B** pada Checkpoint 3. **Lapisan 3 (perbandingan data-driven, pengujian, dan penyempurnaan hibrida)** dikerjakan pada Checkpoint 4.

- Nama / NIM: Noorma Yunita / 26.52.0014
- Data: **sintetis**, bukan fakta dunia nyata.

## Masalah

Memilih himpunan barang dari 100 barang (`knapsack_100.csv`) agar total nilai maksimal tanpa melebihi kapasitas **688** (40% dari total berat 1.722).
Fitness = total nilai - 50 x kelebihan berat (penalti, lambda = 50).

## Isi repositori

| Berkas                     | Fungsi                                                                                                                                         |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `praktikum_w11_starter.py` | Inti GA dan PSO (seleksi, crossover, mutasi, `jalankan_ga`, `jalankan_pso`)                                                                    |
| `proyek_template.py`       | Checkpoint 1: instans knapsack, representasi biner, fitness, uji hitungan tangan, 10 seed vs baseline                                          |
| `praktikum_w12_starter.py` | Alat evaluasi (statistik, kurva rata-rata, konvergensi, penyetelan satu faktor)                                                                |
| `proyek_cp2_template.py`   | Checkpoint 2: pembanding DP, penyetelan parameter, konfigurasi final, percobaan akhir                                                          |
| `praktikum_w13_starter.py` | Alat inti SPK: normalisasi, skor tertimbang, Sugeno orde nol, kategori, daerah abu-abu, kontribusi aturan                                      |
| `praktikum_w14_starter.py` | Praktikum 14 Bagian A: confusion matrix, presisi/recall/F1, MAE/RMSE, pembagian berstrata, pohon menjadi aturan                                |
| `proyek_cp4_template.py`   | Checkpoint 4: perbandingan baseline, SPK, pohon keputusan, hibrida v1.1; analisis kesalahan, sensitivitas                                      |
| `proyek_cp3_template.py`   | Checkpoint 3: SPK fuzzy (2 masukan, 9 aturan), integrasi Pola B, uji unit, 5 skenario, override dan audit log                                  |
| `eksperimen_cp3.py`        | Pembanding (acak, tanpa SPK, DP) dan sensitivitas rentang pengali                                                                              |
| `knapsack_100.csv`         | Data Lapisan 1 (100 barang: id, nilai, berat)                                                                                                  |
| `barang_prioritas.csv`     | Data Lapisan 2 dan 3 (500 barang). Checkpoint 3 memakai 100 baris pertama sebagai instans terintegrasi; Checkpoint 4 memakai label `prioritas` |
| `hasil/`                   | Keluaran percobaan (tabel penyetelan, 10 seed, kurva, ringkasan JSON)                                                                          |

## Cara menjalankan

Butuh Python 3.10 atau lebih baru (dikembangkan dengan Python 3.13).

```
pip install -r requirements.txt
python praktikum_w11_starter.py     # pengujian mandiri inti GA/PSO (semua LULUS)
python praktikum_w12_starter.py     # pengujian mandiri alat evaluasi (semua LULUS)
python proyek_template.py           # uji fitness manual dan 10 seed GA vs baseline acak
python proyek_cp2_template.py       # penyetelan dan percobaan akhir (sekitar 3 menit)
python praktikum_w13_starter.py     # pengujian mandiri alat inti SPK (semua LULUS)
python proyek_cp3_template.py       # SPK, integrasi Pola B, uji unit, skenario, audit log (sekitar 4 detik)
python eksperimen_cp3.py            # pembanding dan sensitivitas pengali (sekitar 9 detik)
```

`proyek_cp2_template.py` menulis `hasil_tuning.csv`, `hasil_10seed.csv`, `kurva_konvergensi.csv/.png`, dan `hasil_cp2.json` ke folder tempat perintah dijalankan. `proyek_cp3_template.py` menulis `hasil_uji_cp3.csv`, `log_keputusan.csv`, dan `hasil_cp3.json`; `eksperimen_cp3.py` menulis `hasil_cp3_eksperimen.json` dan `sensitivitas_pengali.csv`. Salinan hasil yang dilaporkan ada di `hasil/`.

## Konfigurasi dan reproduksibilitas

| Parameter           | Nilai                                                                            |
| ------------------- | -------------------------------------------------------------------------------- |
| Representasi        | Biner, panjang 100                                                               |
| Kapasitas / penalti | 688 / lambda = 50                                                                |
| Populasi / generasi | 100 / 200 (20.100 evaluasi per percobaan)                                        |
| Seleksi             | Turnamen, **k = 3** (konfigurasi final Checkpoint 2; Checkpoint 1 memakai k = 2) |
| Crossover / mutasi  | Satu titik, pc = 0,9 / flip bit, pm = 0,01                                       |
| Elitisme            | 1                                                                                |
| Seed GA             | 0 sampai 9                                                                       |
| Seed baseline acak  | 100 sampai 109                                                                   |

## Konfigurasi SPK dan integrasi (Checkpoint 3)

| Parameter            | Nilai                                                                                            |
| -------------------- | ------------------------------------------------------------------------------------------------ |
| Masukan SPK          | stok (0-60 unit), sisa hari kadaluarsa (0-120 hari)                                              |
| Himpunan fuzzy       | 3 term per masukan (trapesium dan segitiga, jumlah keanggotaan = 1)                              |
| Aturan               | 9 aturan Sugeno orde nol, z antara 5 dan 90                                                      |
| Ambang kategori      | 30 dan 60 (rendah, sedang, tinggi); perlu ditinjau bila jarak ke ambang <= 5                     |
| Pola integrasi       | B: skor SPK -> pengali 0,4 sampai 1,6 -> nilai efektif -> fitness GA                             |
| Instans terintegrasi | 100 baris pertama `barang_prioritas.csv`, kapasitas 628 (40% dari total berat 1.572), penalti 29 |

## Hasil ringkas Checkpoint 3 (10 seed)

| Metode                          | Terbaik | Terburuk | Rata-rata | Simpangan baku |
| ------------------------------- | ------- | -------- | --------- | -------------- |
| GA terintegrasi (nilai efektif) | 3180,5  | 3166,5   | 3173,8    | 5,2            |
| Baseline acak (evaluasi sama)   | 2380,5  | 2228,1   | 2304,8    | 56,9           |
| Optimum DP (nilai efektif)      | 3187,6  |          |           |                |

## Hasil ringkas Checkpoint 2 (10 seed, konfigurasi final)

| Metode                        | Terbaik | Terburuk | Rata-rata | Simpangan baku |
| ----------------------------- | ------- | -------- | --------- | -------------- |
| GA                            | 3826    | 3793     | 3811,8    | 10,0           |
| Baseline acak (evaluasi sama) | 2904    | 2812     | 2844,6    | 32,9           |
| Optimum (pemrograman dinamis) | 3831    |          |           |                |

GA mencapai 99,5% dari optimum; seluruh solusi akhir layak (berat <= 688).

## Versi

Python 3.14, NumPy 2.5.4, matplotlib 3.11.2.

## Checkpoint 4: perbandingan data-driven

Jalankan `python praktikum_w14_starter.py` (18 uji) dan `python proyek_cp4_template.py`. Keluaran disimpan di `hasil/`
(pindahkan dari folder kerja): `hasil_perbandingan.csv`, `aturan_pohon.txt`, `hasil_cp4.json`, `hasil_uji_cp3.csv`.

Data uji 150 baris (30 persen, berstrata, seed 42), fitur turunan `rasio = nilai/berat`:

| Model                                         | Akurasi uji | F1 makro uji |
| --------------------------------------------- | ----------- | ------------ |
| Baseline (kelas mayoritas)                    | 0,5933      | 0,3724       |
| SPK Checkpoint 3 (skor >= 30 menjadi 1)       | 0,6000      | 0,5928       |
| Pohon keputusan (kedalaman 2)                 | 0,9467      | 0,9455       |
| Hibrida v1.1 (SPK + aturan rasio 2,0 dan 3,5) | 0,8933      | 0,8868       |

Rekomendasi: hibrida dengan peninjauan manusia pada zona abu-abu. Perlu scikit-learn (lihat `requirements.txt`).
