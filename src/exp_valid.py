"""E6: dissociation curves and harmonic frequencies from potentials trained on finite-shot data."""
import sys,json,numpy as np
from scipy.optimize import minimize
from common import *
from engine import Engine
from classical import calc
from gp import cart
AMU=1822.888486; HART2CM=219474.6313; BOHR=0.52917721092; MASS=np.array([15.99491,1.00783,1.00783])
eng=Engine(); P=load_pool()
def fci(q): o=eng.evaluate(q); return o['E'],o['grad']
def freqs(gradfun,q0):
    r=minimize(lambda q:gradfun(q)[0],q0,jac=lambda q:gradfun(q)[1],method='BFGS',options={'gtol':1e-9})
    q=r.x; h=1e-3; Hq=np.zeros((3,3))
    for k in range(3):
        qp=q.copy(); qm=q.copy(); qp[k]+=h; qm[k]-=h; Hq[:,k]=(gradfun(qp)[1]-gradfun(qm)[1])/(2*h)
    Hq=0.5*(Hq+Hq.T); J=jac(q); Hx=J.T@Hq@J*BOHR**2            # Eh/bohr^2
    m=np.repeat(MASS,3)*AMU; Hm=Hx/np.sqrt(np.outer(m,m)); w=np.linalg.eigvalsh(Hm)
    f=np.sort(np.sqrt(np.abs(w))*HART2CM)[-3:]
    return dict(q_eq=[float(q[0]),float(q[1]),float(np.rad2deg(q[2]))],E_eq=float(r.fun),freqs=f.tolist())
def model(M,N=1200,rep=0):
    idx=np.random.default_rng(100+rep).permutation(len(P['X']))[:N]
    if M=='exact': E,G,cov=P['E'][idx],P['G'][idx],np.zeros((N,4,4))
    else: s=P['est'][M]; E,G,cov=s['E'][idx],s['G'][idx],s['cov'][idx]
    return GP(True).fit(P['X'][idx],E,G,cov,nhyp=150,rng=np.random.default_rng(rep))
if __name__=='__main__':
    Ms=[float(x) if x!='exact' else 'exact' for x in sys.argv[1].split(',')]; Ns=[int(x) for x in sys.argv[2].split(',')]
    out={'fci':freqs(fci,np.array([1.0,1.0,np.deg2rad(100.)]))}
    th=np.deg2rad(104.5); rs=np.linspace(0.8,1.8,21)
    curves={'sym':[(r,r,th) for r in rs],'single':[(r,0.99,th) for r in rs]}
    out['curves']={k:dict(r=rs.tolist(),FCI=[fci(np.array(q))[0] for q in v],CCSDT=[calc(q,False)['E']['CCSD(T)'] for q in v],CCSD=[calc(q,False)['E']['CCSD'] for q in v]) for k,v in curves.items()}
    out['models']=[]
    for M,N in zip(Ms,Ns):
        for rep in range(3):
            m=model(M,N,rep)
            gf=lambda q: (lambda e,g:(e[0],g[0]))(*m.predict(np.atleast_2d(q)))
            f=freqs(gf,np.array(out['fci']['q_eq'][:2]+[np.deg2rad(out['fci']['q_eq'][2])]))
            cv={k:m.predict(np.array(v))[0].tolist() for k,v in curves.items()}
            out['models'].append(dict(M=M,N=N,rep=rep,freqs=f['freqs'],q_eq=f['q_eq'],curves=cv))
            print(M,N,rep,np.round(f['freqs'],1),flush=True)
    json.dump(out,open('results/valid.json','w'),indent=1)
    print('FCI',out['fci'])
