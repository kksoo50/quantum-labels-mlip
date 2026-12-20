
"""grid_v2.py SYSTEM SCHEME [grad|energy]
Learning grid with emulated finite-shot labels: label = exact + Gaussian noise with the exact label covariance of the scheme
(central-limit approximation of the multinomial shot sampling). Same training subsets and hyperparameter procedure as the Letter."""
import sys, json, pickle, time, numpy as np
sys.path.insert(0, 'src/v2'); sys.path.insert(0, 'src')
import gp2
system, scheme, use_grad = sys.argv[1], sys.argv[2], (len(sys.argv) < 4 or sys.argv[3] != 'energy')
out = f'results/v2/grid_{system}_{scheme}_{"EF" if use_grad else "E"}.json'
if system == 'water':
    import gp as gpw
    D = pickle.load(open('data/v2/water_schemes.pkl', 'rb'))
    T = pickle.load(open('data/test.pkl', 'rb'))
    Xt = np.array([t['q'] for t in T]); Et = np.array([t['E'] for t in T]); Gt = np.array([t['grad'] for t in T]); Jt = np.array([gpw.jac(q) for q in Xt])
    perms = [np.eye(3), gpw.PSWAP]; lmap = [0, 0, 1]
    NS = (100, 200, 400, 800); LEV = (1e5, 3e5, 1e6, 3e6, 1e7)
else:
    import nh3
    D = pickle.load(open('data/v2/nh3_labels.pkl', 'rb'))
    T = D['test']; Xt = np.array([t['q'] for t in T]); Et = np.array([t['E'] for t in T]); Gt = np.array([t['grad'] for t in T]); Jt = np.array([t['J'] for t in T])
    perms = nh3.perm_mats(); lmap = [0, 0, 0, 1, 1, 1]
    NS = (100, 200, 400, 800, 1200); LEV = (1e5, 1e6, 1e7, 1e8)
P = D['pool']; X = np.array([p['q'] for p in P]); E = np.array([p['E'] for p in P]); G = np.array([p['grad'] for p in P]); d = X.shape[1]
# one fixed noise realization per geometry and budget (independent of N), seeded per budget
noisy = {}
for li, M in enumerate(LEV):
    rng = np.random.default_rng(7000+li); C = np.array([p['lab'][scheme][M][0] for p in P]); shots = np.array([p['lab'][scheme][M][1] for p in P])
    L = np.linalg.cholesky(C+1e-30*np.eye(d+1)); z = rng.standard_normal((len(P), d+1))
    Y = np.column_stack([E, G])+np.einsum('nij,nj->ni', L, z)
    noisy[M] = (Y[:, 0], Y[:, 1:], C, shots)
res = []
conds = [(N, M) for N in NS for M in ('exact',)+LEV]
for N, M in conds:
    for rep in range(3 if N < 1200 else 2):
        idx = np.random.default_rng(100+rep).permutation(len(P))[:N]
        if M == 'exact': e, g, c, sh = E[idx], G[idx], np.zeros((N, d+1, d+1)), None
        else:
            e, g, c, sh = noisy[M][0][idx], noisy[M][1][idx], noisy[M][2][idx].copy(), float(noisy[M][3][idx].mean())
        if not use_grad: c = c.copy(); c[:, 1:, :] = 0; c[:, :, 1:] = 0
        t = time.time(); m = gp2.GP(perms, lmap, use_grad).fit(X[idx], e, g, c, nhyp=150, rng=np.random.default_rng(rep))
        r = gp2.score(m, Xt, Et, Gt, Jt); r.update(N=N, M=M, rep=rep, shots_per_geom=sh, hyp=np.exp(m.th).tolist(), sec=time.time()-t)
        res.append(r); print(json.dumps({k: r[k] for k in ('N', 'M', 'rep', 'rel_E', 'max_E', 'rmse_F', 'sec')}), flush=True)
        json.dump(res, open(out, 'w'))
