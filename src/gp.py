"""Gradient-enhanced Gaussian-process potential for H2O in internal coordinates q=(r1,r2,theta),
symmetric under r1<->r2, with known (heteroscedastic, shot-derived) label noise."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
PSWAP=np.array([[0,1,0],[1,0,0],[0,0,1.]])
def kblocks(X1,X2,s2,ell,grad=True):
    il2=1/ell**2; out=None
    for P in (np.eye(3),PSWAP):
        Y=X2@P.T                                   # y = P x'
        d=X1[:,None,:]-Y[None,:,:]; u=d*il2
        k=s2*np.exp(-0.5*np.sum(d*u,-1))
        if not grad:
            out=k if out is None else out+k; continue
        N1,N2=k.shape; B=np.empty((N1,N2,4,4))
        B[...,0,0]=k
        B[...,0,1:]=(k[...,None]*u)@P             # d/dx'_j
        B[...,1:,0]=-k[...,None]*u                 # d/dx_i
        H=k[...,None,None]*(np.diag(il2)[None,None]-u[...,:,None]*u[...,None,:])
        B[...,1:,1:]=H@P
        out=B if out is None else out+B
    return out
def full(B):
    N1,N2=B.shape[:2]; return B.transpose(0,2,1,3).reshape(N1*4,N2*4)
class GP:
    def __init__(self,use_grad=True): self.g=use_grad
    def _K(self,X1,X2,th):
        s2=np.exp(2*th[0]); ell=np.exp(np.array([th[1],th[1],th[2]]))
        B=kblocks(X1,X2,s2,ell,self.g)
        return full(B) if self.g else B
    def _y(self,E,G):
        return (np.column_stack([E-self.mu,G]).ravel() if self.g else E-self.mu)
    def _S(self,cov):
        if self.g:
            N=len(cov); S=np.zeros((4*N,4*N))
            for i in range(N): S[4*i:4*i+4,4*i:4*i+4]=cov[i]
            return S+np.diag(np.tile([1e-10,1e-8,1e-8,1e-8],N))
        return np.diag(cov[:,0,0]+1e-10)
    def nll(self,th,X,y,S):
        K=self._K(X,X,th)+S
        try: L=cho_factor(K,lower=True)
        except np.linalg.LinAlgError: return 1e10
        a=cho_solve(L,y); return 0.5*y@a+np.log(np.diag(L[0])).sum()
    def fit(self,X,E,G,cov,nhyp=200,rng=None,th0=None):
        self.mu=E.mean(); self.X=X
        idx=np.arange(len(X)) if len(X)<=nhyp else (rng or np.random.default_rng(0)).choice(len(X),nhyp,replace=False)
        y_h=self._y(E[idx],G[idx]); S_h=self._S(cov[idx])
        th0=np.array([np.log(max(E.std(),1e-3)),np.log(0.5),np.log(0.5)]) if th0 is None else th0
        bnds=[(np.log(1e-3),np.log(20.)),(np.log(0.05),np.log(5.)),(np.log(0.05),np.log(5.))]
        best=None
        for start in (th0,th0+np.array([0,0.7,0.7]),th0-np.array([0,0.7,0.7])):
            r=minimize(self.nll,start,args=(X[idx],y_h,S_h),method='L-BFGS-B',bounds=bnds)
            if best is None or r.fun<best.fun: best=r
        self.th=best.x
        K=self._K(X,X,self.th)+self._S(cov); self.L=cho_factor(K,lower=True)
        self.alpha=cho_solve(self.L,self._y(E,G)); self.S=self._S(cov); return self
    def predict(self,Xt):
        s2=np.exp(2*self.th[0]); ell=np.exp(np.array([self.th[1],self.th[1],self.th[2]]))
        B=kblocks(Xt,self.X,s2,ell,True)                       # test always predicts E and grad
        Kt=full(B) if self.g else B[...,:,0].reshape(len(Xt),4,len(self.X)).transpose(0,1,2).reshape(len(Xt)*4,len(self.X))
        if not self.g:
            Kt=B[:,:,:,0].transpose(0,2,1).reshape(len(Xt)*4,len(self.X))
        f=(Kt@self.alpha).reshape(len(Xt),4); f[:,0]+=self.mu
        return f[:,0],f[:,1:]
    def noise_var(self,Xt):
        """variance of the prediction caused by label noise alone: w^T S w for energy predictions"""
        s2=np.exp(2*self.th[0]); ell=np.exp(np.array([self.th[1],self.th[1],self.th[2]]))
        B=kblocks(Xt,self.X,s2,ell,True)
        Ke=(full(B)[0::4] if self.g else B[:,:,0,0])
        W=cho_solve(self.L,Ke.T)
        return np.sum(W*(self.S@W),0)
# --- Cartesian forces from internal gradients
def cart(q):
    r1,r2,th=q; return np.array([[0,0,0],[r1,0,0],[r2*np.cos(th),r2*np.sin(th),0]])
def q_of_x(x):
    a=x[1]-x[0]; b=x[2]-x[0]; r1=np.linalg.norm(a); r2=np.linalg.norm(b)
    return np.array([r1,r2,np.arccos(np.clip(a@b/(r1*r2),-1,1))])
def jac(q,h=1e-6):
    x=cart(q).ravel(); J=np.zeros((3,9))
    for i in range(9):
        xp=x.copy(); xm=x.copy(); xp[i]+=h; xm[i]-=h
        J[:,i]=(q_of_x(xp.reshape(3,3))-q_of_x(xm.reshape(3,3)))/(2*h)
    return J
