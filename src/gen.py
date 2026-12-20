"""Generate emulated quantum data: exact FCI labels + finite-shot estimates at several budgets."""
import sys,pickle,numpy as np,time
from engine import Engine,sample_domain
LEVELS=(1e5,3e5,1e6,3e6,1e7,3e7,1e8)
def run(kind,start,stop,out):
    eng=Engine(); rng=np.random.default_rng({'pool':2026,'test':7}[kind])
    qs=[sample_domain(rng) for _ in range(stop)][start:]
    res=[]; t=time.time()
    for i,q in enumerate(qs):
        o=eng.evaluate(q,levels=LEVELS if kind=='pool' else (),seed=10_000*(kind=='pool')+start+i)
        keep=dict(q=o['q'],E=o['E'],grad=o['grad'],gap=o['gap'],c0=o['c'][0],dc0=o['dc'][:,0])
        if 'percov' in o: keep['percov']=o['percov']; keep['est']=o['est']
        res.append(keep)
        if i%50==0: print(kind,start+i,'%.0fs'%(time.time()-t),flush=True); pickle.dump(res,open(out,'wb'))
    pickle.dump(res,open(out,'wb')); print('done',out,flush=True)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
