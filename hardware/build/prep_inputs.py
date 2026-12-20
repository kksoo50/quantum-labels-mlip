"""Builds the classical inputs for the IBM pilot (run once, here; the user's computer needs no PySCF/OpenFermion)."""
import sys, json, numpy as np
sys.path.insert(0,'/home/claude/h2'); sys.path.insert(0,'/home/claude/qde')
import openfermion as of
from pyscf import gto, scf
# ------------------------------------------------------------------ H2
import h2engine as H
e2=H.H2Engine(); P2=H.PAULIS
def lab(k): return [[int(j),o] for j,o in k]
Rs=np.round(np.linspace(0.5,2.0,20),4)
h2=dict(nq=4, paulis=[lab(k) for k in P2], groups=[list(map(int,g)) for g in e2.groups],
        gops=[''.join(go.get(j,'Z') for j in range(4)) for go in e2.gops], geoms=[])
for R in Rs:
    o=e2.evaluate(float(R)); psi=o['psi']
    amp={'00':psi[0b1100],'01':psi[0b1001],'10':psi[0b0110],'11':psi[0b0011]}   # (x=up on B?, y=down on B?)
    h2['geoms'].append(dict(R=float(R),c=o['c'].tolist(),dc=o['dc'].tolist(),E=float(o['E']),dE=float(o['dE']),
                            amp=[float(amp['00']),float(amp['01']),float(amp['10']),float(amp['11'])]))
Rt=np.round(np.linspace(0.5,2.0,151),4)
h2['test']=[dict(R=float(R),E=float(e2.evaluate(float(R))['E']),dE=float(e2.evaluate(float(R))['dE'])) for R in Rt]
json.dump(h2,open('../inputs/h2_inputs.json','w'))
print('H2 ok', len(h2['geoms']), 'settings',len(h2['groups']))
# ------------------------------------------------------------------ H2O (RHF determinant in the Lowdin basis)
import engine as W
ew=W.Engine(); PW=ew.P
def rhf_givens(q):
    mol=gto.M(atom=W.geom(q),basis='sto-3g',unit='Angstrom',verbose=0); mf=scf.RHF(mol).run(verbose=0)
    S=mol.intor('int1e_ovlp'); w,U=np.linalg.eigh(S); Sh=U@np.diag(w**0.5)@U.T; CL=Sh@mf.mo_coeff[:,:5]
    Q=np.zeros((10,14))
    for i in range(5):
        for s in (0,1): Q[2*i+s,s::2]=CL[:,i]
    flat=[(int(i),int(j),float(th)) for layer in of.slater_determinant_preparation_circuit(Q) for (i,j,th,ph) in layer]
    return mf.e_tot, Q, flat
def det_vector(Q):
    return np.real(np.asarray(of.jw_slater_determinant(Q)).ravel())
from scipy.sparse import csr_matrix
def expvals(v):
    out=np.zeros(len(PW))
    for k,p in enumerate(PW):
        if not p: out[k]=1.0; continue
        x=z=0; ny=0
        for j,o in p:
            m=1<<(13-j)
            if o in 'XY': x|=m
            if o in 'YZ': z|=m
            if o=='Y': ny+=1
        b=np.arange(2**14); ph=np.real((1j)**ny)*(1-2*(np.bitwise_count(b&z).astype(np.int64)&1))
        out[k]=float(np.dot(v[b^x],v*ph))
    return out
water=dict(nq=14, paulis=[lab(k) for k in PW], groups=[list(map(int,g)) for g in ew.groups],
           gops=[''.join(go.get(j,'Z') for j in range(14)) for go in ew.gops], coords=['r1 (A)','r2 (A)','theta (rad)'], geoms=[])
for name,q in (('equilibrium',(0.958,0.958,np.deg2rad(104.5))),('stretched',(1.30,0.958,np.deg2rad(104.5)))):
    c,dc=ew.coeffs(q); Ehf,Q,flat=rhf_givens(q); v=det_vector(Q); ev=expvals(v)
    E_state=float(c@ev); G_state=(dc@ev).tolist()
    # finite-difference RHF gradient (envelope-theorem check)
    fd=[]
    for k in range(3):
        qp=list(q); qm=list(q); qp[k]+=1e-4; qm[k]-=1e-4
        fd.append((rhf_givens(qp)[0]-rhf_givens(qm)[0])/2e-4)
    fci=ew.evaluate(q)
    water['geoms'].append(dict(name=name,q=list(q),c=c.tolist(),dc=dc.tolist(),givens=flat,
        E_state=E_state,grad_state=G_state,E_RHF=float(Ehf),grad_RHF_fd=fd,E_FCI=float(fci['E']),grad_FCI=fci['grad'].tolist(),expP_state=ev.tolist()))
    print(name,'E(state) %.8f  E_RHF %.8f  E_FCI %.6f'%(E_state,Ehf,fci['E']),' grad state',np.round(G_state,6),' RHF FD',np.round(fd,6))
json.dump(water,open('../inputs/water_inputs.json','w'))
print('water ok settings',len(water['groups']))
