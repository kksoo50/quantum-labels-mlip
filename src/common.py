import pickle,numpy as np
from gp import GP,jac
LEVELS=(1e5,3e5,1e6,3e6,1e7,3e7,1e8)
def load_pool():
    P=pickle.load(open('data/pool_a.pkl','rb'))+pickle.load(open('data/pool_b.pkl','rb'))
    X=np.array([p['q'] for p in P]); E=np.array([p['E'] for p in P]); G=np.array([p['grad'] for p in P])
    est={M:dict(E=np.array([p['est'][M]['E'] for p in P]),G=np.array([p['est'][M]['grad'] for p in P]),
                cov=np.array([p['est'][M]['cov'] for p in P]),shots=np.array([p['est'][M]['shots'] for p in P])) for M in LEVELS}
    percov=np.array([p['percov'] for p in P]); c0=np.array([p['c0'] for p in P]); dc0=np.array([p['dc0'] for p in P])
    return dict(X=X,E=E,G=G,est=est,percov=percov,c0=c0,dc0=dc0)
def load_test():
    T=pickle.load(open('data/test.pkl','rb'))
    X=np.array([t['q'] for t in T]); E=np.array([t['E'] for t in T]); G=np.array([t['grad'] for t in T])
    J=np.array([jac(q) for q in X]); return dict(X=X,E=E,G=G,J=J)
def score(model,T):
    e,g=model.predict(T['X']); de=e-T['E']
    Fp=-np.einsum('nk,nki->ni',g,T['J']); Ft=-np.einsum('nk,nki->ni',T['G'],T['J'])
    return dict(rmse_E=float(np.sqrt(np.mean(de**2))*1e3),rel_E=float(np.std(de)*1e3),mae_E=float(np.mean(np.abs(de-de.mean()))*1e3),
                max_E=float(np.max(np.abs(de-de.mean()))*1e3),rmse_F=float(np.sqrt(np.mean((Fp-Ft)**2))*1e3))
