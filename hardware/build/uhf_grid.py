import sys, json, numpy as np
sys.path.insert(0,'/home/claude/qde'); sys.path.insert(0,'/home/claude/ibm_pilot/build')
from pyscf import gto, scf, grad
import engine as W
exec(open('prep_uhf.py').read().split("def givens_of")[0].split("src=open")[0])
src=open('prep_uhf.py').read(); exec(src[src.index('R2=0.98941'):src.index('def givens_of')])
Rt=np.round(np.arange(2.60,0.799,-0.025),4); out=[]; dm=None
for r in Rt:
    mol,mf=uhf((float(r),R2,TH),dm); dm=mf.make_rdm1()
    # gradient along r1 by central difference of the same branch
    ep=uhf((float(r)+1e-4,R2,TH),dm)[1].e_tot; em=uhf((float(r)-1e-4,R2,TH),dm)[1].e_tot
    fe=W.Engine().evaluate((float(r),R2,TH))['E'] if False else None
    out.append(dict(r1=float(r),E=float(mf.e_tot),dE=float((ep-em)/2e-4)))
out.sort(key=lambda d:d['r1'])
D=json.load(open('../inputs/water_inputs_uhf.json')); D['scan']['test']=out
json.dump(D,open('../inputs/water_inputs_uhf.json','w'))
E=np.array([d['E'] for d in out]); print(len(out),'grid points; UHF min at r1=%.3f; D_e(2.6)-min = %.1f mEh'%(out[int(np.argmin(E))]['r1'],1e3*(E[-1]-E.min())))
