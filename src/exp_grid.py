"""E2/E3: test error vs number of geometries N and shots per geometry M, energy-only vs energy+gradient labels."""
import sys,json,numpy as np,time
from common import *
NS=(25,50,100,200,400,800,1200); REPS=3
def job(args):
    use_grad,N,M,rep=args
    P=POOL; idx=np.random.default_rng(100+rep).permutation(len(P['X']))[:N]
    if M=='exact': E=P['E'][idx]; G=P['G'][idx]; cov=np.zeros((N,4,4)); shots=None
    else:
        s=P['est'][M]; E=s['E'][idx]; G=s['G'][idx]; cov=s['cov'][idx]; shots=float(s['shots'][idx].mean())
    if not use_grad: cov=cov.copy(); cov[:,1:,:]=0; cov[:,:,1:]=0
    t=time.time(); m=GP(use_grad).fit(P['X'][idx],E,G,cov,nhyp=150,rng=np.random.default_rng(rep))
    r=score(m,TEST); r.update(grad=use_grad,N=N,M=M,rep=rep,shots_per_geom=shots,hyp=np.exp(m.th).tolist(),sec=time.time()-t)
    if M!='exact': r['noise_rmse_model']=float(np.sqrt(m.noise_var(TEST['X']).mean())*1e3)
    return r
if __name__=='__main__':
    POOL=load_pool(); TEST=load_test()
    which=sys.argv[1]; out=sys.argv[2]
    jobs=[(which=='EF',N,M,rep) for N in NS for M in ('exact',)+LEVELS for rep in range(REPS if N<1200 else 2)]
    res=[]
    for j in jobs:
        r=job(j); res.append(r); print(json.dumps({k:r[k] for k in ('grad','N','M','rep','rel_E','rmse_F','sec')}),flush=True)
        json.dump(res,open(out,'w'))
