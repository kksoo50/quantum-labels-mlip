
"""grid_lowM.py water S2: budgets 1e4 and 3e4 per geometry; label covariance percov/M (no minimum-one-shot clipping, which makes it slightly conservative)."""
import sys, json, pickle, time, numpy as np
sys.path.insert(0, 'src/v2'); sys.path.insert(0, 'src')
import gp2, gp as gpw
D = pickle.load(open('data/v2/water_schemes.pkl', 'rb')); P = D['pool']
T = pickle.load(open('data/test.pkl', 'rb'))
Xt = np.array([t['q'] for t in T]); Et = np.array([t['E'] for t in T]); Gt = np.array([t['grad'] for t in T]); Jt = np.array([gpw.jac(q) for q in Xt])
X = np.array([p['q'] for p in P]); E = np.array([p['E'] for p in P]); G = np.array([p['grad'] for p in P]); PC = np.array([p['percov']['S2'] for p in P])
res = []; out = 'results/v2/grid_water_S2_EF_low.json'
for li, M in enumerate((1e4, 3e4)):
    rng = np.random.default_rng(7100+li); C = PC/M; L = np.linalg.cholesky(C); Y = np.column_stack([E, G])+np.einsum('nij,nj->ni', L, rng.standard_normal((len(P), 4)))
    for N in (100, 200, 400, 800):
        for rep in range(3):
            idx = np.random.default_rng(100+rep).permutation(len(P))[:N]; t = time.time()
            m = gp2.GP([np.eye(3), gpw.PSWAP], [0, 0, 1], True).fit(X[idx], Y[idx, 0], Y[idx, 1:], C[idx], nhyp=150, rng=np.random.default_rng(rep))
            r = gp2.score(m, Xt, Et, Gt, Jt); r.update(N=N, M=M, rep=rep, shots_per_geom=M, hyp=np.exp(m.th).tolist(), sec=time.time()-t); res.append(r)
            print(json.dumps({k: r[k] for k in ('N', 'M', 'rep', 'rel_E', 'rmse_F')}), flush=True); json.dump(res, open(out, 'w'))
