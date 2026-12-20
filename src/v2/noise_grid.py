"""noise_grid.py PART  (PART = floor or budget)
floor : potentials trained on biased labels without shot noise (regularized with the M = 1e8 covariance), N = 200 and 400,
        for every scheme and p; gives the bias floor of eq 3 through the learner.
budget: labels with bias and shot noise (covariance gamma^2 * per-shot covariance / M), and the same without bias,
        N = 200, M = 1e6, 1e7, 1e8, to test eq 3 with the mitigation overhead."""
import sys, json, pickle, time, numpy as np
sys.path.insert(0, 'src/v2'); sys.path.insert(0, 'src')
import gp2, gp as gpw, qlab, noise_model as nm
part = sys.argv[1]
D = pickle.load(open('data/v2/noise_pool.pkl', 'rb'))['pool']
T = pickle.load(open('data/test.pkl', 'rb'))
Xt = np.array([t['q'] for t in T]); Et = np.array([t['E'] for t in T]); Gt = np.array([t['grad'] for t in T]); Jt = np.array([gpw.jac(q) for q in Xt])
X = np.array([p['q'] for p in D]); E = np.array([p['E'] for p in D]); G = np.array([p['grad'] for p in D])
EP = np.array([p['ep'] for p in D], float); C = np.array([p['c'] for p in D]); DC = np.array([p['dc'] for p in D])
PC = np.array([p['percov'] for p in D]); PCR = np.array([p['percov_ro'] for p in D])
# string masks (same order as the engine)
def geom_w(q):
    r1, r2, th = q
    return [['O', (0., 0., 0.)], ['H', (r1, 0., 0.)], ['H', (r2*np.cos(th), r2*np.sin(th), 0.)]]
W = qlab.Molecule('water', geom_w, 7, 10, 3)
A = nm.anticomm_matrix(W.xs, W.zs); FRO = nm.readout_fid(W.xs, W.zs)
perms = [np.eye(3), gpw.PSWAP]; lmap = [0, 0, 1]
def labels_bias(fac):
    d = (fac - 1.0)[None, :] * EP
    return (C * d).sum(1), np.einsum('nkp,np->nk', DC, d)
def fit_score(idx, e, g, cov, rep):
    m = gp2.GP(perms, lmap, True).fit(X[idx], e, g, cov, nhyp=150, rng=np.random.default_rng(rep))
    return gp2.score(m, Xt, Et, Gt, Jt)
PS = (1e-3, 2e-3, 4e-3, 1e-2, 2e-2, 5e-2, 1e-1, 2e-1)
res = []; out = f'results/v2/noise_{part}.json'
if part == 'floor':
    for p in PS:
        sch, lam = nm.schemes(p, A, FRO)
        for name, (fac, g2, ro) in sch.items():
            bE, bG = labels_bias(fac)
            base = (PCR if ro else PC) * g2 / 1e8
            for N in (200, 400):
                for rep in range(3):
                    idx = np.random.default_rng(100 + rep).permutation(len(D))[:N]
                    t = time.time(); r = fit_score(idx, E[idx] + bE[idx], G[idx] + bG[idx], base[idx].copy(), rep)
                    r.update(p=p, scheme=name, N=N, rep=rep, gamma2=g2, beta_dense=float(np.std(bE) * 1e3), sec=time.time() - t)
                    res.append(r); print(json.dumps({k: r[k] for k in ('p', 'scheme', 'N', 'rep', 'rel_E', 'rmse_F', 'beta_dense')}), flush=True)
                    json.dump(res, open(out, 'w'))
else:
    for p in (4e-3, 2e-2):
        sch, lam = nm.schemes(p, A, FRO)
        for name in ('readout correction', 'PEC + readout', 'ZNE + readout'):
            fac, g2, ro = sch[name]; bE, bG = labels_bias(fac)
            for li, M in enumerate((1e6, 1e7, 1e8)):
                cov = (PCR if ro else PC) * g2 / M
                L = np.linalg.cholesky(cov + 1e-30 * np.eye(4)); z = np.random.default_rng(8000 + li).standard_normal((len(D), 4))
                nz = np.einsum('nij,nj->ni', L, z)
                for with_bias in (True, False):
                    for rep in range(3):
                        idx = np.random.default_rng(100 + rep).permutation(len(D))[:200]
                        e = E[idx] + nz[idx, 0] + (bE[idx] if with_bias else 0); g = G[idx] + nz[idx, 1:] + (bG[idx] if with_bias else 0)
                        t = time.time(); r = fit_score(idx, e, g, cov[idx].copy(), rep)
                        r.update(p=p, scheme=name, M=M, N=200, rep=rep, bias=with_bias, gamma2=g2, T=200 * M, sec=time.time() - t)
                        res.append(r); print(json.dumps({k: r[k] for k in ('p', 'scheme', 'M', 'bias', 'rep', 'rel_E', 'rmse_F')}), flush=True)
                        json.dump(res, open(out, 'w'))
print('done')
