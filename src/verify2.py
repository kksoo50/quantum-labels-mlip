"""V5: shot-noise resampling at one geometry. V6: model-independence of the cost law (symmetric polynomial fit instead of GP)."""
import json,numpy as np,time
from engine import Engine
from common import load_pool,load_test,LEVELS
out=json.load(open('results/verify.json'))
# ---- V5
eng=Engine(); q=(1.30,1.10,np.deg2rad(110.)); M=1e5; R=40
est=[]; t=time.time()
for s in range(R):
    o=eng.evaluate(q,levels=(M,),seed=90000+s); est.append([o['est'][M]['E']]+list(o['est'][M]['grad']))
est=np.array(est); exact=np.array([o['E']]+list(o['grad'])); pred=np.sqrt(np.diag(o['percov'])/o['est'][M]['shots'])
out['shot_resampling']=dict(geometry=list(q),M=M,repeats=R,mean_error=(est.mean(0)-exact).tolist(),sem=(est.std(0,ddof=1)/np.sqrt(R)).tolist(),
    empirical_sd=est.std(0,ddof=1).tolist(),predicted_sd=pred.tolist(),sec=time.time()-t)
# ---- V6 polynomial potential (same data, different model)
P=load_pool(); TT=load_test()
def feats(Q):
    u=(Q[:,0]+Q[:,1])/2; v=(Q[:,0]-Q[:,1])**2; th=Q[:,2]
    cols=[]
    for a in range(7):
        for b in range(4):
            for c in range(7):
                if a+2*b+c<=6: cols.append((u-1.3)**a*(v*4)**b*(th-1.92)**c)
    return np.array(cols).T
def dfeats(Q,h=1e-6):
    G=[]
    for k in range(3):
        Qp=Q.copy();Qm=Q.copy();Qp[:,k]+=h;Qm[:,k]-=h; G.append((feats(Qp)-feats(Qm))/(2*h))
    return G
def fit(idx,E,G,cov,lam=1e-10):
    X=P['X'][idx]; F=feats(X); dF=dfeats(X)
    wE=1/np.sqrt(cov[:,0,0]); A=[F*wE[:,None]]; b=[E*wE]
    for k in range(3):
        w=1/np.sqrt(cov[:,k+1,k+1]); A.append(dF[k]*w[:,None]); b.append(G[:,k]*w)
    A=np.vstack(A); b=np.concatenate(b); c=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@b); return c
Ft=feats(TT['X']); dFt=dfeats(TT['X'])
rows=[]
for N in (200,400,1200):
    for M in LEVELS:
        for rep in range(3):
            idx=np.random.default_rng(100+rep).permutation(1200)[:N]; s=P['est'][M]
            c=fit(idx,s['E'][idx],s['G'][idx],s['cov'][idx])
            e=Ft@c; de=e-TT['E']; g=np.stack([d@c for d in dFt],1)
            Fp=-np.einsum('nk,nki->ni',g,TT['J']); Fr=-np.einsum('nk,nki->ni',TT['G'],TT['J'])
            rows.append(dict(N=N,M=M,rep=rep,T=float(N*s['shots'][idx].mean()),rel_E=float(np.std(de)*1e3),rmse_F=float(np.sqrt(np.mean((Fp-Fr)**2))*1e3)))
# exact-label floor of polynomial model
idx=np.arange(1200); c=fit(idx,P['E'],P['G'],np.tile(np.diag([1e-8,1e-6,1e-6,1e-6]),(1200,1,1)))
de=Ft@c-TT['E']; floor=float(np.std(de)*1e3)
s1=np.sqrt(np.mean(P['percov'][:,0,0]))
agg={}
for r in rows: agg.setdefault((r['N'],r['M']),[]).append(r)
summ=[dict(N=N,M=M,T=np.mean([x['T'] for x in v]),rel_E=np.mean([x['rel_E'] for x in v]),rmse_F=np.mean([x['rmse_F'] for x in v])) for (N,M),v in agg.items()]
nd=[r for r in summ if r['rel_E']>3*floor]
slope=float(np.polyfit(np.log([r['T'] for r in nd]),np.log([r['rel_E'] for r in nd]),1)[0])
kap=[(r['rel_E']*1e-3)**2*r['T']/s1**2 for r in nd]
out['polynomial_model']=dict(n_basis=int(Ft.shape[1]),exact_label_floor_mEh=floor,slope_E=slope,kappa_median=float(np.median(kap)),kappa_iqr=[float(np.percentile(kap,25)),float(np.percentile(kap,75))],
    table=[{k:(float(v) if not isinstance(v,int) else v) for k,v in r.items()} for r in sorted(summ,key=lambda r:(r['N'],r['M']))])
json.dump(out,open('results/verify.json','w'),indent=1)
print(json.dumps({k:v for k,v in out.items() if k in ('shot_resampling',)},indent=1))
pm=out['polynomial_model']; print('poly basis',pm['n_basis'],'floor',pm['exact_label_floor_mEh'],'slope',pm['slope_E'],'kappa',pm['kappa_median'],pm['kappa_iqr'])
for r in pm['table']: print(r['N'],'%.0e'%r['M'],'T=%.2e'%r['T'],'rel %.3f F %.2f'%(r['rel_E'],r['rmse_F']))
