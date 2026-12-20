import numpy as np,pickle,json,sys
from gp1d import GP1
MODE=sys.argv[1]; OUT=sys.argv[2]
D=pickle.load(open('data.pkl','rb')); P=D['pool']; T=D['test']; LV=D['levels']
X=np.array([p['R'] for p in P]); E=np.array([p['E'] for p in P]); G=np.array([p['dE'] for p in P])
Xt=np.array([t['R'] for t in T]); Et=np.array([t['E'] for t in T]); Gt=np.array([t['dE'] for t in T])
def score(m):
    e,g=m.predict(Xt); de=e-Et
    return dict(rel_E=float(np.std(de)*1e3),rmse_F=float(np.sqrt(np.mean((g-Gt)**2))*1e3),max_E=float(np.max(np.abs(de-de.mean()))*1e3))
NS=(5,10,20,40,80,160); REPS=8; res=[]
for grad in (True,False):
    for N in NS:
        for rep in range(REPS):
            idx=np.random.default_rng(50+rep).choice(len(X),N,replace=False); idx.sort()
            for M in ('exact',)+LV:
                if M=='exact': e,gg,cov,spg=E[idx],G[idx],np.zeros((N,2,2)),None
                else:
                    e=np.array([P[i]['est'][M]['E'] for i in idx]); gg=np.array([P[i]['est'][M]['dE'] for i in idx])
                    cov=np.array([P[i]['est'][M]['cov'] if MODE=='est' else np.einsum('gij,g->ij',np.nan_to_num(P[i]['Vg']),1/np.maximum(1,np.floor(M*P[i]['f']).astype(int))) for i in idx]); spg=float(np.mean([P[i]['est'][M]['shots'] for i in idx]))
                if not grad: cov=cov.copy(); cov[:,1,:]=0; cov[:,:,1]=0
                m=GP1(grad).fit(X[idx],e,gg,cov)
                r=score(m); r.update(grad=grad,N=N,M=M,rep=rep,spg=spg,ell=float(np.exp(m.th[1])),s=float(np.exp(m.th[0])))
                if M!='exact':
                    W=m.weights(Xt); S=m.S; r['noise_model']=float(np.sqrt(np.mean(np.sum(W*(S@W.T).T,1)))*1e3)
                res.append(r)
        print(grad,N,flush=True)
json.dump(res,open(OUT,'w'))
