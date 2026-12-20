"""E4: shot noise averages out; systematic label bias does not."""
import json,pickle,numpy as np,time
from common import *
POOL=load_pool(); TEST=load_test()
C=pickle.load(open('data/classical_pool.pkl','rb')); CT=pickle.load(open('data/classical_test.pkl','rb'))
n=len(C); assert np.allclose(np.array([c['q'] for c in C]),POOL['X'][:n])
X=POOL['X'][:n]
def depol(p,M):
    s=POOL['est'][M]; c0=POOL['c0'][:n]; dc0=POOL['dc0'][:n]
    E=c0+(1-p)*(s['E'][:n]-c0); G=dc0+(1-p)*(s['G'][:n]-dc0); return E,G,s['cov'][:n]*(1-p)**2
src={'FCI exact':(POOL['E'][:n],POOL['G'][:n],np.zeros((n,4,4)))}
for M in (1e6,1e7):
    s=POOL['est'][M]; src[f'FCI {M:.0e} shots']=(s['E'][:n],s['G'][:n],s['cov'][:n])
for k in ('MP2','CCSD','CCSD(T)'):
    src[k]=(np.array([c['E'][k] for c in C]),np.array([c['grad'][k] for c in C]),np.zeros((n,4,4)))
for p in (1e-3,1e-2):
    src[f'depolarized p={p:g}, 1e7 shots']=depol(p,1e7)
    src[f'depolarized p={p:g}, exact']=depol(p,1e7)[:2]+(np.zeros((n,4,4)),)
    E,G,_=depol(p,1e7); s=POOL['est'][1e7]
    src[f'depolarized p={p:g}, exact']=(POOL['c0'][:n]+(1-p)*(POOL['E'][:n]-POOL['c0'][:n]),POOL['dc0'][:n]+(1-p)*(POOL['G'][:n]-POOL['dc0'][:n]),np.zeros((n,4,4)))
# intrinsic (no-ML) errors on the test set
intr={}
Et=TEST['E']
for k in ('RHF','MP2','CCSD','CCSD(T)'):
    d=np.array([c['E'][k] for c in CT])-Et; intr[k]=dict(rel=float(np.std(d)*1e3),max=float(np.max(np.abs(d-d.mean()))*1e3),mean=float(d.mean()*1e3))
T0=pickle.load(open('data/test.pkl','rb')); c0t=np.array([t['c0'] for t in T0])
for p in (1e-3,1e-2):
    d=(c0t+(1-p)*(Et-c0t))-Et; intr[f'depolarized p={p:g}']=dict(rel=float(np.std(d)*1e3),max=float(np.max(np.abs(d-d.mean()))*1e3),mean=float(d.mean()*1e3))
print(json.dumps(intr,indent=1))
res=[]
for name,(E,G,cov) in src.items():
    for N in (25,50,100,200,400):
        for rep in range(3):
            idx=np.random.default_rng(500+rep).permutation(n)[:N]
            m=GP(True).fit(X[idx],E[idx],G[idx],cov[idx],nhyp=150,rng=np.random.default_rng(rep))
            r=score(m,TEST); r.update(source=name,N=N,rep=rep); res.append(r)
        print(name,N,'rel_E %.3f'%np.mean([x['rel_E'] for x in res if x['source']==name and x['N']==N]),flush=True)
json.dump(dict(runs=res,intrinsic=intr),open('results/bias.json','w'),indent=1)
