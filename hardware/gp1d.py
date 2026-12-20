"""Gradient-enhanced GP in one coordinate R, with known per-geometry 2x2 shot covariance (E, dE/dR)."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
def kern(a,b,s2,l,grad):
    d=a[:,None]-b[None,:]; k=s2*np.exp(-0.5*d**2/l**2)
    if not grad: return k
    il=1/l**2; B=np.empty((len(a),2,len(b),2))
    B[:,0,:,0]=k; B[:,0,:,1]=k*d*il; B[:,1,:,0]=-k*d*il; B[:,1,:,1]=k*(il-d**2*il**2)
    return B.reshape(2*len(a),2*len(b))
class GP1:
    def __init__(self,grad=True): self.g=grad
    def _S(self,cov):
        if self.g:
            S=np.zeros((2*len(cov),)*2)
            for i,c in enumerate(cov): S[2*i:2*i+2,2*i:2*i+2]=c
            return S+np.diag(np.tile([1e-10,1e-8],len(cov)))
        return np.diag(cov[:,0,0]+1e-10)
    def _y(self,E,G): return np.column_stack([E-self.mu,G]).ravel() if self.g else E-self.mu
    def nll(self,th,X,y,S):
        K=kern(X,X,np.exp(2*th[0]),np.exp(th[1]),self.g)+S
        try: L=cho_factor(K,lower=True)
        except np.linalg.LinAlgError: return 1e10
        return 0.5*y@cho_solve(L,y)+np.log(np.diag(L[0])).sum()
    def fit(self,X,E,G,cov,th=None):
        self.mu=E.mean(); self.X=X; y=self._y(E,G); S=self._S(cov)
        if th is None:
            best=None
            for l0 in (0.2,0.4,0.8):
                r=minimize(self.nll,[np.log(max(E.std(),1e-3)),np.log(l0)],args=(X,y,S),method='L-BFGS-B',
                           bounds=[(np.log(1e-3),np.log(20)),(np.log(0.03),np.log(5))])
                if best is None or r.fun<best.fun: best=r
            th=best.x
        self.th=np.array(th); K=kern(X,X,np.exp(2*th[0]),np.exp(th[1]),self.g)+S
        self.L=cho_factor(K,lower=True); self.alpha=cho_solve(self.L,y); self.S=S; return self
    def kstar(self,Xt):
        s2,l=np.exp(2*self.th[0]),np.exp(self.th[1])
        B=kern(Xt,self.X,s2,l,True)                                  # (2Nt, 2N)
        return B if self.g else B[:,0::2]
    def predict(self,Xt):
        f=(self.kstar(Xt)@self.alpha).reshape(len(Xt),2); return f[:,0]+self.mu,f[:,1]
    def weights(self,Xt):
        """weights w (rows: predicted E at each Xt) on the label vector y"""
        return cho_solve(self.L,self.kstar(Xt)[0::2].T).T
