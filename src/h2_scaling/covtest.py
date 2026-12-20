import numpy as np,pickle
from gp1d import GP1
import sys
D=pickle.load(open(sys.argv[1],'rb')); P=D['pool']; T=D['test']
X=np.array([p['R'] for p in P]); Xt=np.array([t['R'] for t in T]); Et=np.array([t['E'] for t in T])
def truecov(p,M):
    n=np.maximum(D['nmin'],np.floor(M*p['f']).astype(int)); return np.einsum('gij,g->ij',p['Vg'],1/np.maximum(n,1))
for M in (1000,3000,10000):
  for N in (40,160):
    a=[];b=[]
    for rep in range(8):
        idx=np.sort(np.random.default_rng(50+rep).choice(len(X),N,replace=False))
        e=np.array([P[i]['est'][M]['E'] for i in idx]); g=np.array([P[i]['est'][M]['dE'] for i in idx])
        for cov,L in ((np.array([P[i]['est'][M]['cov'] for i in idx]),a),(np.array([truecov(P[i],M) for i in idx]),b)):
            m=GP1(True).fit(X[idx],e,g,cov); L.append(np.std(m.predict(Xt)[0]-Et)*1e3)
    print(M,N,'estimated cov %.3f   true cov %.3f'%(np.mean(a),np.mean(b)))
p=P[100]; print('shots per setting at M=1000:',np.maximum(1,np.floor(1000*p['f']).astype(int)))
