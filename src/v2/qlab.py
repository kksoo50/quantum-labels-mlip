
"""qlab.py - emulated finite-shot quantum labels for any small molecule (Lowdin AO basis, Jordan-Wigner).
H(q) = sum_P c_P(q) P on a fixed Pauli list; dE/dq = sum_P (dc_P/dq) <P> (Hellmann-Feynman, FCI in the basis).
Measurement schemes: qubit-wise commuting (QWC) or fully commuting (FC) groups; the single-shot covariance of
[E, dE/dq_1..d] for each group is exact: Cov_g = sum_{P,Q in g} w_P w_Q^T (<PQ> - <P><Q>)."""
import numpy as np, os, pickle, time
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from pyscf import gto
import openfermion as of
def pc(a): return np.bitwise_count(a).astype(np.int64)
CACHE=os.path.join(os.environ.get('CS_WORKDIR','/tmp'),'.cache','v2')

class Molecule:
    def __init__(self, name, geom_fn, norb, nel, d, basis='sto-3g', cache=CACHE):
        self.name, self.geom_fn, self.norb, self.nel, self.d, self.basis = name, geom_fn, norb, nel, d, basis
        self.nq = 2*norb; self.dim = 2**self.nq; os.makedirs(cache, exist_ok=True); self.cache = cache
        self.PAIRS = [(p,q) for p in range(norb) for q in range(p,norb)]
        self.QUADS = [(a,b) for i,a in enumerate(self.PAIRS) for b in self.PAIRS[i:]]
        self._build_map(); self._build_sector(); self._build_sub()
    # ---------------- integrals
    def lowdin_integrals(self, q):
        mol = gto.M(atom=self.geom_fn(q), basis=self.basis, unit='Angstrom', verbose=0)
        S = mol.intor('int1e_ovlp'); h = mol.intor('int1e_kin')+mol.intor('int1e_nuc'); eri = mol.intor('int2e')
        w, U = np.linalg.eigh(S); X = U@np.diag(w**-0.5)@U.T
        h1 = X.T@h@X; g = np.einsum('pi,qj,rk,sl,pqrs->ijkl', X, X, X, X, eri, optimize=True)
        return mol.energy_nuc(), h1, g
    def integral_vector(self, h1, g):
        return np.array([h1[p,q] for (p,q) in self.PAIRS]+[g[a[0],a[1],b[0],b[1]] for (a,b) in self.QUADS])
    def _fop_one(self, p, q):
        f = of.FermionOperator()
        for s in (0,1):
            f += of.FermionOperator(((2*p+s,1),(2*q+s,0)), 1.0)
            if p != q: f += of.FermionOperator(((2*q+s,1),(2*p+s,0)), 1.0)
        return f
    def _fop_two(self, pq, rs):
        (p,q),(r,s) = pq, rs; eq = set()
        for a,b in ((p,q),(q,p)):
            for c,d in ((r,s),(s,r)):
                eq.add((a,b,c,d)); eq.add((c,d,a,b))
        f = of.FermionOperator()
        for (a,b,c,d) in eq:
            for s1 in (0,1):
                for s2 in (0,1):
                    i,j,k,l = 2*a+s1, 2*c+s2, 2*d+s2, 2*b+s1
                    if i == j or k == l: continue
                    f += of.FermionOperator(((i,1),(j,1),(k,0),(l,0)), 0.5)
        return f
    def _build_map(self):
        fn = f'{self.cache}/{self.name}_map.pkl'
        if os.path.exists(fn):
            M = pickle.load(open(fn,'rb'))
        else:
            cols = [of.jordan_wigner(self._fop_one(p,q)).terms for (p,q) in self.PAIRS]
            cols += [of.jordan_wigner(self._fop_two(a,b)).terms for (a,b) in self.QUADS]
            keys = {(): 0}
            for t in cols:
                for k in t:
                    if k not in keys: keys[k] = len(keys)
            A = np.zeros((len(keys), len(cols)))
            for j,t in enumerate(cols):
                for k,v in t.items():
                    assert abs(v.imag) < 1e-12; A[keys[k], j] += v.real
            pl = [None]*len(keys)
            for k,i in keys.items(): pl[i] = k
            M = dict(A=A, paulis=pl); pickle.dump(M, open(fn,'wb'))
        self.A, self.paulis = M['A'], M['paulis']; self.nP = len(self.paulis)
        xs = np.zeros(self.nP, np.int64); zs = np.zeros(self.nP, np.int64); ny = np.zeros(self.nP, np.int64)
        for k,p in enumerate(self.paulis):
            for (j,op) in p:
                m = 1 << (self.nq-1-j)
                if op in 'XY': xs[k] |= m
                if op in 'YZ': zs[k] |= m
                if op == 'Y': ny[k] += 1
        self.xs, self.zs, self.ny = xs, zs, ny
    # ---------------- particle-number / Sz sector
    def _build_sector(self):
        b = np.arange(self.dim, dtype=np.int64)
        amask = sum(1 << (self.nq-1-j) for j in range(0, self.nq, 2))
        ok = (pc(b) == self.nel) & (pc(b & amask) == self.nel//2)
        self.SUB = b[ok]; self.NS = len(self.SUB)
        self.POS = -np.ones(self.dim, np.int64); self.POS[self.SUB] = np.arange(self.NS)
    def _build_sub(self):
        """sparse in-sector action of every Pauli string: entries (row, col, sign, string)"""
        fn = f'{self.cache}/{self.name}_sub.npz'
        if os.path.exists(fn):
            z = np.load(fn); self.e_row, self.e_col, self.e_sgn, self.e_sid = z['r'], z['c'], z['s'], z['k']
        else:
            R=[];C=[];S=[];K=[]
            for k in range(self.nP):
                if self.ny[k] % 2: continue                         # purely imaginary: zero for real H and real psi
                i2 = self.POS[self.SUB ^ self.xs[k]]; v = i2 >= 0
                if not v.any(): continue
                par = pc(self.SUB[v] & self.zs[k]) & 1
                sgn = (1-2*par) * (1 if self.ny[k] % 4 == 0 else -1)
                R.append(i2[v].astype(np.int32)); C.append(np.nonzero(v)[0].astype(np.int32)); S.append(sgn.astype(np.int8)); K.append(np.full(v.sum(), k, np.int32))
            self.e_row, self.e_col, self.e_sgn, self.e_sid = [np.concatenate(a) for a in (R,C,S,K)]
            np.savez(fn, r=self.e_row, c=self.e_col, s=self.e_sgn, k=self.e_sid)
        lin = self.e_row.astype(np.int64)*self.NS + self.e_col
        self.u_lin, self.e_inv = np.unique(lin, return_inverse=True)
        self.u_row = (self.u_lin // self.NS).astype(np.int32); self.u_col = (self.u_lin % self.NS).astype(np.int32)
    # ---------------- coefficients, ground state, expectations
    def coeffs(self, q, h=1e-4):
        def cvec(qq):
            en, h1, g = self.lowdin_integrals(qq); c = self.A@self.integral_vector(h1, g); c[0] += en; return c
        c = cvec(q); dc = []
        for k in range(self.d):
            qp = np.array(q, float); qm = np.array(q, float); qp[k] += h; qm[k] -= h; dc.append((cvec(qp)-cvec(qm))/(2*h))
        return c, np.array(dc)
    def ground(self, c):
        vals = np.bincount(self.e_inv, weights=self.e_sgn*c[self.e_sid], minlength=len(self.u_lin))
        H = sp.csr_matrix((vals, (self.u_row, self.u_col)), shape=(self.NS, self.NS))
        w, V = eigsh(H, k=2, which='SA', tol=1e-12)
        o = np.argsort(w); psi = V[:, o[0]]; return w[o[0]], psi/np.linalg.norm(psi), w[o[1]]-w[o[0]]
    def expP(self, psi):
        return np.bincount(self.e_sid, weights=self.e_sgn*psi[self.e_row]*psi[self.e_col], minlength=self.nP)
    def expvals(self, xs, zs, ny, psi, chunk=256):
        """<P> for arbitrary strings (masks), real psi in the sector"""
        out = np.zeros(len(xs))
        for s in range(0, len(xs), chunk):
            x = xs[s:s+chunk, None]; z = zs[s:s+chunk, None]; n = ny[s:s+chunk]
            i2 = self.POS[self.SUB[None, :] ^ x]; v = i2 >= 0
            sgn = 1-2*(pc(self.SUB[None, :] & z) & 1)
            val = np.where(v, psi[np.where(v, i2, 0)]*psi[None, :]*sgn, 0.).sum(1)
            ph = np.where(n % 2 == 1, 0., np.where(n % 4 == 0, 1., -1.))   # i^ny; odd ny -> imaginary -> 0 for real psi
            out[s:s+chunk] = ph*val
        return out
    # ---------------- product of two Pauli strings in (x,z) form:  P(x,z) = i^{x.z} X^x Z^z
    @staticmethod
    def product(x1, z1, x2, z2):
        x3 = x1 ^ x2; z3 = z1 ^ z2
        e = (pc(x1 & z1) + pc(x2 & z2) - pc(x3 & z3) + 2*pc(z1 & x2)) % 4
        return x3, z3, pc(x3 & z3), e          # PQ = i^e P(x3,z3)
    def evaluate(self, q, need_psi=False):
        c, dc = self.coeffs(q); E, psi, gap = self.ground(c); ep = self.expP(psi)
        assert abs(c@ep - E) < 1e-8, (c@ep, E)
        out = dict(q=np.array(q), E=E, grad=dc@ep, gap=gap, c0=c[0], dc0=dc[:, 0])
        if need_psi: out.update(c=c, dc=dc, psi=psi, ep=ep)
        return out

# ---------------- grouping
def commute(x1, z1, x2, z2):
    return (pc((x1 & z2) ^ (z1 & x2)) % 2) == 0
def qwc_ok(x1, z1, x2, z2):
    s1 = x1 | z1; s2 = x2 | z2; ov = s1 & s2
    return ((x1 & ov) == (x2 & ov)) & ((z1 & ov) == (z2 & ov))
def group(mol, order, kind):
    groups = []; gx = []; gz = []
    for k in order:
        x, z = mol.xs[k], mol.zs[k]
        placed = False
        for gi in range(len(groups)):
            if kind == 'qwc':
                if qwc_ok(x, z, gx[gi], gz[gi]): groups[gi].append(k); gx[gi] |= x; gz[gi] |= z; placed = True; break
            else:
                mx = mol.xs[groups[gi]]; mz = mol.zs[groups[gi]]
                if commute(x, z, mx, mz).all(): groups[gi].append(k); placed = True; break
        if not placed: groups.append([k]); gx.append(int(x)); gz.append(int(z))
    return groups
def pair_tables(mol, groups):
    """for each group: index pairs (a<=b) and the unique product strings with their phase"""
    keys = {}; P1=[];P2=[];G=[];U=[];PH=[]
    for gi, g in enumerate(groups):
        g = np.array(g)
        ia, ib = np.triu_indices(len(g))
        a = g[ia]; b = g[ib]
        x3, z3, ny3, e = Molecule.product(mol.xs[a], mol.zs[a], mol.xs[b], mol.zs[b])
        assert np.all(e % 2 == 0), 'non-Hermitian product inside a commuting group'
        for j in range(len(a)):
            kk = (int(x3[j]), int(z3[j]))
            if kk not in keys: keys[kk] = len(keys)
            U.append(keys[kk])
        P1.append(a); P2.append(b); G.append(np.full(len(a), gi)); PH.append(np.where(e == 0, 1., -1.))
    ux = np.array([k[0] for k in keys], np.int64); uz = np.array([k[1] for k in keys], np.int64)
    uny = pc(ux & uz).astype(np.int64)
    return dict(a=np.concatenate(P1), b=np.concatenate(P2), g=np.concatenate(G), u=np.array(U), ph=np.concatenate(PH), ux=ux, uz=uz, uny=uny, ng=len(groups))
def group_covs(mol, T, W, psi, ep):
    """exact single-shot covariance of the (1+d)-vector W@s for every group: (ng, 1+d, 1+d)"""
    epq = mol.expvals(T['ux'], T['uz'], T['uny'], psi)[T['u']]*T['ph']
    a, b = T['a'], T['b']
    cterm = epq - ep[a]*ep[b]                                   # Cov(P,Q) single shot
    wa = W[:, a]; wb = W[:, b]; off = (a != b).astype(float)
    contrib = np.einsum('ip,jp->pij', wa, wb)*cterm[:, None, None]
    contrib = contrib + off[:, None, None]*np.einsum('ip,jp->pij', wb, wa)*cterm[:, None, None]
    D = W.shape[0]; out = np.zeros((T['ng'], D, D))
    np.add.at(out, T['g'], contrib)
    return out
