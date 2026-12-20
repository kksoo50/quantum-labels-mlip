"""Water geometries for a hardware harmonic-frequency test (RHF determinant on the QPU)."""
import sys, json, numpy as np
import openfermion as of
sys.path.insert(0,'/home/claude/qde'); sys.path.insert(0,'/home/claude/ibm_pilot/build')
from scipy.optimize import minimize
from pyscf import gto, scf
import engine as W
src=open('prep_inputs.py').read(); a=src.index('import engine as W'); b=src.index('water=dict(')
exec(src[a:b])            # rhf_givens, det_vector, expvals, ew, PW, of
def erhf(q): return rhf_givens(q)[0]
res=minimize(lambda x: erhf((x[0],x[0],x[1])),[0.99,np.deg2rad(100.)],method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-11,maxiter=400))
r0,t0=res.x; q0=(r0,r0,t0); print('RHF/STO-3G minimum r=%.5f A theta=%.3f deg E=%.8f'%(r0,np.rad2deg(t0),res.fun))
h=0.10; d=np.deg2rad(10.)
G=[('minimum',q0),('r1_short',(r0-h,r0,t0)),('r1_long',(r0+h,r0,t0)),('theta_small',(r0,r0,t0-d)),('theta_large',(r0,r0,t0+d)),('stretched',(1.30,r0,t0))]
water=dict(nq=14,paulis=[lab for lab in json.load(open('../inputs/water_inputs.json'))['paulis']],
           groups=json.load(open('../inputs/water_inputs.json'))['groups'],gops=json.load(open('../inputs/water_inputs.json'))['gops'],
           coords=['r1 (A)','r2 (A)','theta (rad)'],geoms=[],freq=dict(h=h,dtheta=d,center=list(q0)))
for name,q in G:
    c,dc=ew.coeffs(q); Ehf,Q,flat=rhf_givens(q); v=det_vector(Q); ev=expvals(v)
    fci=ew.evaluate(q)
    water['geoms'].append(dict(name=name,q=list(q),c=c.tolist(),dc=dc.tolist(),givens=flat,E_state=float(c@ev),grad_state=(dc@ev).tolist(),
                               E_RHF=float(Ehf),E_FCI=float(fci['E']),grad_FCI=fci['grad'].tolist(),expP_state=ev.tolist()))
    print('%-12s q=(%.4f, %.4f, %.2f deg)  E_state=%.6f  grad=%s'%(name,q[0],q[1],np.rad2deg(q[2]),c@ev,np.round(dc@ev,5)))
json.dump(water,open('../inputs/water_inputs_freq.json','w'))
print('written')
