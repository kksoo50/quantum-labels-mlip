import h2engine as h, numpy as np, pickle, time, sys
NMIN=int(sys.argv[1]); OUT=sys.argv[2]
LEVELS=(1000,3000,10000,30000,100000,300000,1000000)
e=h.H2Engine(); rng=np.random.default_rng(7)
Rs=np.sort(rng.uniform(0.5,2.0,400)); t=time.time()
pool=[]
for i,R in enumerate(Rs):
    o=e.evaluate(R,LEVELS,seed=1000+i,nmin=NMIN); o.pop('probs'); o.pop('psi'); pool.append(o)
test=[]
for R in np.linspace(0.52,1.98,147):
    o=e.evaluate(R); test.append(dict(R=R,E=o['E'],dE=o['dE']))
pickle.dump(dict(pool=pool,test=test,levels=LEVELS,paulis=h.PAULIS,groups=e.groups,gops=e.gops,nmin=NMIN),open(OUT,'wb'))
print('done',time.time()-t)
