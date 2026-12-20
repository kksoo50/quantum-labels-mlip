"""Smallest single-shot standard deviation of each label, sqrt(<O^2> - <O>^2) in the exact ground state,
for O = H and dH/dq_k (SI Section S13, Table S16). Writes results/v2/observable_limits.json."""
import sys, json, pickle, numpy as np, scipy.sparse as sp
sys.path.insert(0, 'src/v2'); import qlab, nh3
def sector_op(mol, c):
    vals = np.bincount(mol.e_inv, weights=mol.e_sgn*c[mol.e_sid], minlength=len(mol.u_lin))
    return sp.csr_matrix((vals, (mol.u_row, mol.u_col)), shape=(mol.NS, mol.NS))
def var_limits(mol, q):
    o = mol.evaluate(q, need_psi=True); psi = o['psi']; out = []
    for cv in [o['c']] + list(o['dc']):
        v = sector_op(mol, cv) @ psi; out.append(np.sqrt(max(v @ v - (psi @ v) ** 2, 0.0)))
    return np.array(out)
def geom_w(q):
    r1, r2, th = q
    return [['O', (0., 0., 0.)], ['H', (r1, 0., 0.)], ['H', (r2*np.cos(th), r2*np.sin(th), 0.)]]
W = qlab.Molecule('water', geom_w, 7, 10, 3)
rng = np.random.default_rng(123)
refs = [tuple(rng.uniform((0.80, 0.80, np.deg2rad(85.)), (1.80, 1.80, np.deg2rad(135.)))) for _ in range(12)]
LW = np.array([var_limits(W, q) for q in refs])
A = qlab.Molecule('nh3', nh3.geom, 8, 10, 6)
D = pickle.load(open('data/v2/nh3_labels.pkl', 'rb')); qs = [p['q'] for p in D['pool'][:8]]
LA = np.array([var_limits(A, q) for q in qs])
json.dump(dict(water_limit_mean=LW.mean(0).tolist(), water_limit_per_geom=LW.tolist(), nh3_limit_mean=LA.mean(0).tolist(), nh3_n=len(qs)),
          open('results/v2/observable_limits.json', 'w'), indent=1)
