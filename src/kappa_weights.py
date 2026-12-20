"""SI Table S6: kappa from the GP weights, eps^2 = <b_c^2> + kappa_var sigma1^2/T, for the training sets of exp_grid.py.
Usage: python src/kappa_weights.py EF results/kappa_weights_EF.json   (or E for energy-only labels)"""
import sys,json,numpy as np; sys.path.insert(0,'src')
from common import *
from gp import GP,kblocks,full
from scipy.linalg import cho_solve
POOL=load_pool(); TEST=load_test(); Xt=TEST['X']; Et=TEST['E']; s1=19.737
which=sys.argv[1]; out=sys.argv[2]
grid=[(N,M) for N in (100,200,400,800) for M in (1e6,1e7)] if which=='EF' else [(N,M) for N in (400,1200) for M in (1e7,1e8)]
res=[]
for N,M in grid:
    for rep in range(3 if N<1200 else 2):
        idx=np.random.default_rng(100+rep).permutation(len(POOL['X']))[:N]
        s=POOL['est'][M]; E=s['E'][idx]; G=s['G'][idx]; cov=s['cov'][idx].copy()
        ug=(which=='EF')
        if not ug: cov[:,1:,:]=0; cov[:,:,1:]=0
        g=GP(ug).fit(POOL['X'][idx],E,G,cov,nhyp=150,rng=np.random.default_rng(rep))
        s2=np.exp(2*g.th[0]); ell=np.exp(np.array([g.th[1],g.th[1],g.th[2]]))
        B=kblocks(Xt,POOL['X'][idx],s2,ell,ug); Ke=full(B)[0::4] if ug else B
        W=cho_solve(g.L,Ke.T).T
        k=4 if ug else 1; u=np.zeros(k*N); u[0::k]=1
        V=W+np.outer(1-W@u,u/N)                      # exact weights: prediction = V y
        Yex=(np.column_stack([POOL['E'][idx],POOL['G'][idx]]).ravel() if ug else POOL['E'][idx])
        yno=(np.column_stack([E,G]).ravel() if ug else E)
        pred=V@yno; eobs=np.std(pred-Et)
        bint=V@Yex-Et; eint=np.std(bint)               # same weights on exact labels: interpolation + smoothing error
        Vc=V-V.mean(0); vn=np.mean(np.sum(Vc*(Vc@g.S),1))   # shot-noise variance of relative energies
        T=N*M
        r=dict(N=N,M=M,rep=rep,eobs=eobs*1e3,eint=eint*1e3,enoise=np.sqrt(vn)*1e3,epred=np.sqrt(eint**2+vn)*1e3,
               k_var=vn*T/s1**2,k_bias=eint**2*T/s1**2,k_pred=(eint**2+vn)*T/s1**2,k_obs=eobs**2*T/s1**2,
               sumw_mean=float((W@u).mean()),sumV=float((V@u).mean()),Neff=float(1/np.mean(np.sum(V[:,0::k]**2,1))))
        res.append(r); print(json.dumps({a:(round(b,4) if isinstance(b,float) else b) for a,b in r.items()}),flush=True)
        json.dump(res,open(out,'w'))
