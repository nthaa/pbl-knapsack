"""Eksperimen pendukung Checkpoint 1: pembanding DP, seluruh seed, uji penalti kecil, kurva konvergensi."""
import numpy as np, json
import proyek_template as P
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from praktikum_w11_starter import jalankan_ga

def dp_optimum():
    best = np.zeros(P.KAPASITAS + 1, int)
    for v, w in zip(P.NILAI, P.BERAT):
        best[w:] = np.maximum(best[w:], best[:P.KAPASITAS + 1 - w] + v)
    return int(best[P.KAPASITAS])

def jalankan(lam):
    P.LAMBDA = lam; out = []; riw = []
    for s in range(10):
        ind, f, r, ev = jalankan_ga(P.fitness, P.buat_individu, seed=s, **P.KONFIG_GA)
        out.append(dict(seed=s, fitness=f, nilai=int((ind*P.NILAI).sum()), berat=int((ind*P.BERAT).sum()),
                        layak=bool((ind*P.BERAT).sum() <= P.KAPASITAS)))
        riw.append(r)
    return out, np.array(riw), ev

opt = dp_optimum(); print('DP optimum =', opt)
hasil, riw, ev = jalankan(50.0)
for h in hasil: print(h)
base = np.array([P.baseline_acak(ev, 100+s) for s in range(10)])
f = np.array([h['fitness'] for h in hasil])
print('GA', f.max(), f.min(), f.mean(), f.std(ddof=1), ' %opt rata-rata', f.mean()/opt*100)
print('acak', base.max(), base.min(), base.mean(), base.std(ddof=1), base.mean()/opt*100)
print('base per seed', base.tolist())
# percobaan wajib: penalti sangat kecil
kecil = {}
for lam in (0.5, 2.0, 5.0):
    h2, _, _ = jalankan(lam); kecil[lam] = h2
    print('lambda', lam, 'layak:', sum(x['layak'] for x in h2), '/10', 'berat rata-rata', np.mean([x['berat'] for x in h2]),
          'nilai rata-rata', np.mean([x['nilai'] for x in h2]))
P.LAMBDA = 50.0
# kurva konvergensi (riwayat per generasi; baseline: best-so-far per budget setara)
plt.figure(figsize=(7,4))
for r in riw: plt.plot(r, color='#9bb7d4', lw=.8)
plt.plot(riw.mean(0), color='#1f4e79', lw=2, label='GA (rata-rata 10 seed)')
plt.axhline(opt, color='green', ls='--', label=f'Optimum DP = {opt}')
plt.axhline(base.mean(), color='#c0504d', ls=':', label=f'Baseline acak (rata-rata) = {base.mean():.0f}')
plt.xlabel('Generasi'); plt.ylabel('Fitness terbaik'); plt.legend(loc='lower right'); plt.grid(alpha=.3)
plt.title('Kurva konvergensi GA knapsack 100 barang'); plt.tight_layout(); plt.savefig('kurva_cp1.png', dpi=200)
json.dump(dict(opt=opt, ev=int(ev), hasil=hasil, base=base.tolist(), kecil={str(k):v for k,v in kecil.items()},
               konv=[float(riw.mean(0)[g]) for g in (0,10,50,100,150,200)]), open('hasil_cp1.json','w'), indent=1)
