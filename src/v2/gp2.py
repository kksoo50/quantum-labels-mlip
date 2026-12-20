
"""gp2.py - gradient-enhanced GP potential in d internal coordinates, symmetrized over a permutation group,
with known (heteroscedastic) label covariance. Same model as gp.py of the Letter, generalized to any d."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
def kblocks(X1, X2, s2, ell, perms, grad=True):
    il2 = 1/ell**2; d = X1.shape[1]; out = None
    for P in perms:
        Y = X2@P.T; D = X1[:, None, :]-Y[None, :, :]; u = D*il2
        k = s2*np.exp(-0.5*np.sum(D*u, -1))
        if not grad:
            out = k if out is None else out+k; continue
        B = np.empty(k.shape+(d+1, d+1))
        B[..., 0, 0] = k
        B[..., 0, 1:] = (k[..., None]*u)@P
        B[..., 1:, 0] = -k[..., None]*u
        B[..., 1:, 1:] = (k[..., None, None]*(np.diag(il2)[None, None]-u[..., :, None]*u[..., None, :]))@P
        out = B if out is None else out+B
    return out
def full(B):
    N1, N2, a, b = B.shape; return B.transpose(0, 2, 1, 3).reshape(N1*a, N2*b)
class GP:
    def __init__(self, perms, lmap, use_grad=True):
        self.perms = perms; self.lmap = np.array(lmap); self.g = use_grad; self.d = len(lmap)
    def ell(self, th): return np.exp(th[1+self.lmap])
    def K(self, X1, X2, th, chunk=150):
        s2 = np.exp(2*th[0]); ell = self.ell(th); D = self.d+1
        if not self.g: return kblocks(X1, X2, s2, ell, self.perms, False)
        out = np.empty((len(X1)*D, len(X2)*D))
        for s in range(0, len(X1), chunk):
            out[s*D:(s+chunk)*D] = full(kblocks(X1[s:s+chunk], X2, s2, ell, self.perms, True))
        return out
    def _y(self, E, G): return np.column_stack([E-self.mu, G]).ravel() if self.g else E-self.mu
    def _S(self, cov):
        if self.g:
            N, D = len(cov), self.d+1; S = np.zeros((N*D, N*D))
            for i in range(N): S[D*i:D*i+D, D*i:D*i+D] = cov[i]
            return S+np.diag(np.tile([1e-10]+[1e-8]*self.d, N))
        return np.diag(cov[:, 0, 0]+1e-10)
    def nll(self, th, X, y, S):
        try: L = cho_factor(self.K(X, X, th)+S, lower=True)
        except np.linalg.LinAlgError: return 1e10
        a = cho_solve(L, y); return 0.5*y@a+np.log(np.diag(L[0])).sum()
    def fit(self, X, E, G, cov, nhyp=150, rng=None, th0=None):
        self.mu = E.mean(); self.X = X
        idx = np.arange(len(X)) if len(X) <= nhyp else (rng or np.random.default_rng(0)).choice(len(X), nhyp, replace=False)
        y_h = self._y(E[idx], G[idx]); S_h = self._S(cov[idx])
        th0 = np.array([np.log(max(E.std(), 1e-3)), np.log(0.5), np.log(0.5)]) if th0 is None else th0
        bnds = [(np.log(1e-3), np.log(20.)), (np.log(0.05), np.log(5.)), (np.log(0.05), np.log(5.))]
        best = None
        for start in (th0, th0+np.array([0, 0.7, 0.7]), th0-np.array([0, 0.7, 0.7])):
            r = minimize(self.nll, start, args=(X[idx], y_h, S_h), method='L-BFGS-B', bounds=bnds)
            if best is None or r.fun < best.fun: best = r
        self.th = best.x; self.cov = cov
        K = self.K(X, X, self.th); D = self.d+1 if self.g else 1
        jit = np.array([1e-10]+[1e-8]*self.d) if self.g else np.array([1e-10])
        for i in range(len(X)):
            if self.g: K[D*i:D*i+D, D*i:D*i+D] += cov[i]+np.diag(jit)
            else: K[i, i] += cov[i, 0, 0]+1e-10
        self.L = cho_factor(K, lower=True, overwrite_a=True, check_finite=False); del K
        self.alpha = cho_solve(self.L, self._y(E, G)); return self
    def predict(self, Xt):
        s2 = np.exp(2*self.th[0]); ell = self.ell(self.th); D = self.d+1
        B = kblocks(Xt, self.X, s2, ell, self.perms, True)
        Kt = full(B) if self.g else B[:, :, :, 0].transpose(0, 2, 1).reshape(len(Xt)*D, len(self.X))
        f = (Kt@self.alpha).reshape(len(Xt), D); f[:, 0] += self.mu
        return f[:, 0], f[:, 1:]
    def energy_weights(self, Xt):
        """exact weights V (n_test x n_labels) with prediction = V @ y (prior mean folded in)"""
        s2 = np.exp(2*self.th[0]); ell = self.ell(self.th); D = self.d+1
        B = kblocks(Xt, self.X, s2, ell, self.perms, self.g)
        Ke = full(B)[0::D] if self.g else B
        Wt = cho_solve(self.L, Ke.T).T; k = D if self.g else 1
        u = np.zeros(Wt.shape[1]); u[0::k] = 1
        return Wt+np.outer(1-Wt@u, u/len(self.X))
def score(model, X, E, G, J):
    e, g = model.predict(X); de = e-E
    Fp = -np.einsum('nk,nki->ni', g, J); Ft = -np.einsum('nk,nki->ni', G, J)
    return dict(rmse_E=float(np.sqrt(np.mean(de**2))*1e3), rel_E=float(np.std(de)*1e3), max_E=float(np.max(np.abs(de-de.mean()))*1e3),
                rmse_F=float(np.sqrt(np.mean((Fp-Ft)**2))*1e3))
