"""Fisher-information formalism of SI Section S15: test of eq S15.1 on the depolarized potentials and the
two-point (pair) analysis of the depolarization bias. Writes results/v2/bias_formalism.json."""
import pickle, json, collections, numpy as np
T = pickle.load(open('data/test.pkl', 'rb'))
q = np.array([t['q'] for t in T]); Dv = np.array([t['E'] - t['c0'] for t in T]); gD = np.array([t['grad'] - t['dc0'] for t in T])
sD = Dv.std(); G = np.sqrt(np.mean(np.sum(gD ** 2, 1))); eps = 1.6e-3
i, j = np.triu_indices(len(T), 1); dist = np.linalg.norm(q[i] - q[j], axis=1); aD = np.abs(Dv[i] - Dv[j])
thr = dict(rms_surface=eps / sD, pair_rms=eps / np.sqrt(np.mean(aD ** 2)), pair_p95=eps / np.quantile(aD, 0.95), pair_max=eps / aD.max())
bins = np.linspace(0, dist.max(), 41); mid = 0.5 * (bins[1:] + bins[:-1])
def stat(f): return [float(f(aD[(dist >= a) & (dist < b)])) if ((dist >= a) & (dist < b)).sum() > 50 else float('nan') for a, b in zip(bins[:-1], bins[1:])]
R = json.load(open('results/bias.json'))['runs']; m = collections.defaultdict(list)
for r in R: m[(r['source'], r['N'])].append(r['rel_E'])
m = {k: float(np.mean(v)) for k, v in m.items()}; comp = []
for p in ('0.001', '0.01'):
    for N in (50, 100, 200, 400):
        noise = m[('FCI 1e+07 shots', N)]; beta = float(p) * sD * 1e3; obs = m[(f'depolarized p={p}, 1e7 shots', N)]
        comp.append(dict(p=float(p), N=N, noise=noise, beta=beta, obs=obs, pred=float(np.hypot(noise, beta))))
json.dump(dict(s_D=sD, span=float(Dv.max() - Dv.min()), G_rms=G, thresholds=thr, comp=comp, bins_mid=mid.tolist(),
               q95=stat(lambda x: np.quantile(x, 0.95)), median=stat(np.median)), open('results/v2/bias_formalism.json', 'w'), indent=1)
