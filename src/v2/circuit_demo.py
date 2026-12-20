"""Measurement circuits of SI Section S14 (Figure S2): one qubit-wise commuting setting of water and a Bell-basis
measurement of a fully commuting triple, applied gate by gate to the exact 14-qubit ground state and sampled.
Writes results/v2/circuit_demo.json."""
import sys, pickle, json, numpy as np
sys.path.insert(0, 'src/v2'); import qlab
def geom_w(q):
    r1, r2, th = q
    return [['O', (0., 0., 0.)], ['H', (r1, 0., 0.)], ['H', (r2*np.cos(th), r2*np.sin(th), 0.)]]
W = qlab.Molecule('water', geom_w, 7, 10, 3); n = 14
gq = pickle.load(open('data/v2/water_schemes.pkl', 'rb'))['meta']['groups_qwc']
def letters(k):
    x, z = int(W.xs[k]), int(W.zs[k])
    return ''.join('I' if not ((x >> j) & 1 or (z >> j) & 1) else ('X' if not (z >> j) & 1 else ('Z' if not (x >> j) & 1 else 'Y')) for j in range(n))
q0 = (1.10, 1.30, np.deg2rad(104.5)); o = W.evaluate(q0, need_psi=True); c, ep = o['c'], o['ep']
psi = np.zeros(2 ** n); psi[W.SUB] = o['psi']; idx = np.arange(2 ** n)
Hd = np.array([[1, 1], [1, -1]]) / np.sqrt(2); Sd = np.diag([1, -1j])
def apply1(v, U, j):
    t = np.tensordot(U, v.reshape([2] * n), axes=([1], [n - 1 - j])); return np.moveaxis(t, 0, n - 1 - j).reshape(-1)
def cnot(v, a, b):
    t = v.reshape([2] * n).copy(); axa, axb = n - 1 - a, n - 1 - b; sl = [slice(None)] * n; sl[axa] = 1
    t[tuple(sl)] = np.flip(t[tuple(sl)], axis=axb - (1 if axb > axa else 0)); return t.reshape(-1)
def sign(bits, k): return 1 - 2 * (qlab.pc(np.asarray(bits) & (int(W.xs[k]) | int(W.zs[k]))) & 1)
wt = np.array([np.abs(c[g]).sum() for g in gq])
gi = [i for i in np.argsort(-wt) if any(('X' in letters(k)) or ('Y' in letters(k)) for k in gq[i]) and len(gq[i]) >= 6][0]; G = gq[gi]
basis = ['I'] * n
for k in G:
    for j, L in enumerate(letters(k)):
        if L != 'I': basis[j] = L
w = psi.astype(complex)
for j, L in enumerate(basis):
    if L == 'X': w = apply1(w, Hd, j)
    elif L == 'Y': w = apply1(apply1(w, Sd, j), Hd, j)
pr = np.abs(w) ** 2
print('max |<P>_circuit - <P>_exact| =', max(abs(np.sum(pr * sign(idx, k)) - ep[k]) for k in G))
cG = c[G]; var1 = sum(cG[a] * cG[b] * (np.sum(pr * sign(idx, G[a]) * sign(idx, G[b])) - ep[G[a]] * ep[G[b]]) for a in range(len(G)) for b in range(len(G)))
rng = np.random.default_rng(2026); conv = []
for M in (10 ** 2, 10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
    e = [cG @ np.array([sign(s, k).mean() for k in G]) - cG @ ep[G] for s in (rng.choice(2 ** n, size=M, p=pr) for _ in range(200))]
    conv.append(dict(M=M, mean=float(np.mean(e)), sd=float(np.std(e, ddof=1))))
a, b = 10, 12
pb = np.abs(apply1(cnot(psi.astype(complex), a, b), Hd, a)) ** 2; ba = (idx >> a) & 1; bb = (idx >> b) & 1
bell = dict(XX=float(np.sum(pb * (1 - 2 * ba))), YY=float(-np.sum(pb * (1 - 2 * ba) * (1 - 2 * bb))), ZZ=float(np.sum(pb * (1 - 2 * bb))))
json.dump(dict(geometry=list(q0), setting_index=int(gi), basis=''.join(basis), n_strings=len(G), setting_sd=float(np.sqrt(var1)), conv=conv, bell_from_circuit=bell),
          open('results/v2/circuit_demo.json', 'w'), indent=1)
