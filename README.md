# PBL Sistem Cerdas (AI-201): Pemilihan Barang (Knapsack 0/1)

Sistem pendukung keputusan tiga lapisan untuk memilih barang. Status saat ini: **Lapisan 1 (optimisasi, GA biner) selesai** pada Checkpoint 1 dan 2. Lapisan 2 (aturan/fuzzy) dan Lapisan 3 (pohon keputusan) dikerjakan pada checkpoint berikutnya.

- Nama / NIM: Noorma Yunita / 26520014
- Data: **sintetis**, bukan fakta dunia nyata.

## Masalah
Memilih himpunan barang dari 100 barang (`knapsack_100.csv`) agar total nilai maksimal tanpa melebihi kapasitas **688** (40% dari total berat 1.722).
Fitness = total nilai - 50 x kelebihan berat (penalti, lambda = 50).

## Isi repositori
| Berkas | Fungsi |
|---|---|
| `praktikum_w11_starter.py` | Inti GA dan PSO (seleksi, crossover, mutasi, `jalankan_ga`, `jalankan_pso`) |
| `proyek_template.py` | Checkpoint 1: instans knapsack, representasi biner, fitness, uji hitungan tangan, 10 seed vs baseline |
| `praktikum_w12_starter.py` | Alat evaluasi (statistik, kurva rata-rata, konvergensi, penyetelan satu faktor) |
| `proyek_cp2_template.py` | Checkpoint 2: pembanding DP, penyetelan parameter, konfigurasi final, percobaan akhir |
| `knapsack_100.csv` | Data Lapisan 1 (100 barang: id, nilai, berat) |
| `barang_prioritas.csv` | Data Lapisan 2 dan 3 (500 barang, akan dipakai di Checkpoint 3) |
| `hasil/` | Keluaran percobaan (tabel penyetelan, 10 seed, kurva, ringkasan JSON) |

## Cara menjalankan
Butuh Python 3.10 atau lebih baru (dikembangkan dengan Python 3.14).

```
pip install -r requirements.txt
python praktikum_w11_starter.py     # pengujian mandiri inti GA/PSO (semua LULUS)
python praktikum_w12_starter.py     # pengujian mandiri alat evaluasi (semua LULUS)
python proyek_template.py           # uji fitness manual dan 10 seed GA vs baseline acak
python proyek_cp2_template.py       # penyetelan dan percobaan akhir (sekitar 3 menit)
```

`proyek_cp2_template.py` menulis `hasil_tuning.csv`, `hasil_10seed.csv`, `kurva_konvergensi.csv/.png`, dan `hasil_cp2.json` ke folder tempat perintah dijalankan. Salinan hasil yang dilaporkan ada di `hasil/`.

## Konfigurasi dan reproduksibilitas
| Parameter | Nilai |
|---|---|
| Representasi | Biner, panjang 100 |
| Kapasitas / penalti | 688 / lambda = 50 |
| Populasi / generasi | 100 / 200 (20.100 evaluasi per percobaan) |
| Seleksi | Turnamen, **k = 3** (konfigurasi final Checkpoint 2; Checkpoint 1 memakai k = 2) |
| Crossover / mutasi | Satu titik, pc = 0,9 / flip bit, pm = 0,01 |
| Elitisme | 1 |
| Seed GA | 0 sampai 9 |
| Seed baseline acak | 100 sampai 109 |

## Hasil ringkas (10 seed, konfigurasi final)
| Metode | Terbaik | Terburuk | Rata-rata | Simpangan baku |
|---|---|---|---|---|
| GA | 3826 | 3793 | 3811,8 | 10,0 |
| Baseline acak (evaluasi sama) | 2904 | 2812 | 2844,6 | 32,9 |
| Optimum (pemrograman dinamis) | 3831 | | | |

GA mencapai 99,5% dari optimum; seluruh solusi akhir layak (berat <= 688).

## Versi
Python 3.14, NumPy 2.5.4, matplotlib 3.11.2.
