"""Classical approximate labels in the same STO-3G basis: MP2, CCSD, CCSD(T) energies and analytic gradients,
converted to internal-coordinate gradients g_q from dE/dx = J^T g_q."""
import os,sys,pickle,numpy as np,time
from pyscf import gto,scf,mp,cc
from pyscf.grad import ccsd_t as gradt
from engine import geom,sample_domain
from gp import jac
BOHR=0.52917721092
def calc(q,grad):
    mol=gto.M(atom=geom(q),basis='sto-3g',unit='Angstrom',verbose=0)
    mf=scf.RHF(mol); mf.conv_tol=1e-11; mf.kernel()
    m=mp.MP2(mf).run(); c=cc.CCSD(mf); c.conv_tol=1e-10; c.max_cycle=500; c.kernel()
    et=c.ccsd_t()
    E={'RHF':mf.e_tot,'MP2':m.e_tot,'CCSD':c.e_tot,'CCSD(T)':c.e_tot+et}; out={'q':np.array(q),'E':E,'conv':bool(c.converged and mf.converged)}
    if grad:
        J=jac(q); G={}
        for k,gx in (('MP2',m.nuc_grad_method().kernel()),('CCSD',c.nuc_grad_method().kernel()),('CCSD(T)',gradt.Gradients(c).kernel())):
            gx=np.asarray(gx).ravel()/BOHR                      # Eh/Angstrom
            G[k]=np.linalg.lstsq(J.T,gx,rcond=None)[0]
        out['grad']=G
    return out
def run(kind,start,stop,out,grad):
    rng=np.random.default_rng({'pool':2026,'test':7}[kind]); qs=[sample_domain(rng) for _ in range(stop)][start:]
    res=[];t=time.time()
    for i,q in enumerate(qs):
        res.append(calc(q,grad))
        if i%25==0: print(kind,start+i,'%.0fs'%(time.time()-t),flush=True); pickle.dump(res,open(out,'wb'))
    pickle.dump(res,open(out,'wb')); print('done',flush=True)
if __name__=='__main__': run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5]=='1')
