
import sys, time, pickle, numpy as np, multiprocessing as mp
sys.path.insert(0, 'src/v2'); import qlab
LEVELS=(1e5,3e5,1e6,3e6,1e7,3e7,1e8)
def geom_w(q):
    r1, r2, th = q
    return [['O', (0., 0., 0.)], ['H', (r1, 0., 0.)], ['H', (r2*np.cos(th), r2*np.sin(th), 0.)]]
W = qlab.Molecule('water', geom_w, 7, 10, 3)
rng = np.random.default_rng(123); refs = [tuple(rng.uniform((0.80,0.80,np.deg2rad(85.)),(1.80,1.80,np.deg2rad(135.)))) for _ in range(12)]
acc = np.zeros(W.nP)
for q in refs:
    c, dc = W.coeffs(q); acc += np.abs(c)+np.abs(dc).sum(0)*0.1
acc[0] = 0; keep = np.where(acc > 1e-9)[0]; order = keep[np.argsort(-acc[keep])]
gq = qlab.group(W, order, 'qwc'); gf = qlab.group(W, order, 'fc')
TQ = qlab.pair_tables(W, gq); TF = qlab.pair_tables(W, gf)
VQ=[];VF=[]
for q in refs:
    o=W.evaluate(q,need_psi=True); Wt=np.vstack([o['c'],o['dc']])
    VQ.append(qlab.group_covs(W,TQ,Wt,o['psi'],o['ep'])[:,0,0]); VF.append(qlab.group_covs(W,TF,Wt,o['psi'],o['ep'])[:,0,0])
fQopt=np.sqrt(np.maximum(np.array(VQ),0)).mean(0); fQopt/=fQopt.sum()
fFopt=np.sqrt(np.maximum(np.array(VF),0)).mean(0); fFopt/=fFopt.sum()
def lab_cov(covs, f, M): return np.einsum('gij,g->ij', covs, 1/np.maximum(1., M*f)), float(np.maximum(1., M*f).sum())
def job(q):
    o=W.evaluate(q,need_psi=True); Wt=np.vstack([o['c'],o['dc']]); c=o['c']
    CQ=qlab.group_covs(W,TQ,Wt,o['psi'],o['ep']); CF=qlab.group_covs(W,TF,Wt,o['psi'],o['ep'])
    wQ=np.array([np.abs(c[g]).sum() for g in gq]); wQ/=wQ.sum(); wF=np.array([np.abs(c[g]).sum() for g in gf]); wF/=wF.sum()
    sch={'S0':(CQ,wQ),'S1':(CQ,fQopt),'S2w':(CF,wF),'S2':(CF,fFopt)}
    r=dict(q=np.array(q),E=o['E'],grad=o['grad'],c0=o['c0'],dc0=o['dc0'],percov={},lab={})
    for k,(C,f) in sch.items():
        r['percov'][k]=np.einsum('gij,g->ij',C,1/f)
        if k in ('S0','S2'): r['lab'][k]={M:lab_cov(C,f,M) for M in LEVELS}
    r['ideal_sigma1']=float(np.sqrt(np.maximum(CF[:,0,0],0)).sum())
    return r
if __name__=='__main__':
    P=pickle.load(open('data/pool_a.pkl','rb'))+pickle.load(open('data/pool_b.pkl','rb'))
    qs=[p['q'] for p in P]; t=time.time()
    with mp.get_context('fork').Pool(2) as pool: R=pool.map(job, qs, chunksize=20)
    meta=dict(groups_qwc=gq,groups_fc=gf,f_qwc_opt=fQopt,f_fc_opt=fFopt,order=order,levels=LEVELS)
    pickle.dump(dict(meta=meta,pool=R),open('data/v2/water_schemes.pkl','wb'))
    print('done', len(R), round(time.time()-t,1), 's')
