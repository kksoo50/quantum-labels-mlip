"""Water bond-breaking scan: UHF determinant in the Lowdin basis, prepared on the QPU by Givens rotations."""
import sys, json, numpy as np
sys.path.insert(0,'/home/claude/qde'); sys.path.insert(0,'/home/claude/ibm_pilot/build')
import openfermion as of
from pyscf import gto, scf
src=open('prep_inputs.py').read(); a=src.index('import engine as W'); b=src.index('water=dict(')
exec(src[a:b])            # ew, PW, det_vector, expvals
R2=0.98941; TH=np.deg2rad(100.027)
def uhf(q, dm0=None):
    mol=gto.M(atom=W.geom(q),basis='sto-3g',unit='Angstrom',verbose=0)
    mf=scf.UHF(mol); mf.conv_tol=1e-12
    if dm0 is None:
        dm=mf.get_init_guess(); mf.kernel(dm)
    else: mf.kernel(dm0)
    for _ in range(6):                    # follow internal instabilities down to the lowest UHF solution
        mo,stable=mf.stability(return_status=True)[0::2] if False else (None,None)
        mo1,_,st,_=mf.stability(return_status=True)
        if st: break
        mf.kernel(mf.make_rdm1(mo1,mf.mo_occ))
    return mol, mf
def givens_of(mol, mf):
    S=mol.intor('int1e_ovlp'); w,U=np.linalg.eigh(S); Sh=U@np.diag(w**0.5)@U.T
    Q=np.zeros((10,14))
    for s in (0,1):
        CL=Sh@mf.mo_coeff[s][:,:5]
        for i in range(5): Q[2*i+s,s::2]=CL[:,i]
    lay=of.slater_determinant_preparation_circuit(Q)
    assert all(abs(ph)<1e-12 for L in lay for (_,_,_,ph) in L)
    return Q,[(int(i),int(j),float(th)) for L in lay for (i,j,th,ph) in L]
D=json.load(open('../build/water_inputs_original.json'))
water=dict(nq=14,paulis=D['paulis'],groups=D['groups'],gops=D['gops'],coords=['r1 (A)','r2 (A)','theta (rad)'],geoms=[],
           scan=dict(state='UHF',r2=R2,theta=TH))
dm_prev=None
for r1 in [2.5,2.0,1.5,1.2,0.99,0.85]:          # start stretched so the broken-symmetry branch is followed inward
    q=(r1,R2,TH); mol,mf=uhf(q,dm_prev); dm_prev=mf.make_rdm1()
    mfr=scf.RHF(mol).run(verbose=0)
    Q,flat=givens_of(mol,mf); v=det_vector(Q); ev=expvals(v)
    c,dc=ew.coeffs(q); E_state=float(c@ev); G=(dc@ev)
    fd=[]
    for k in range(3):
        qp=list(q); qm=list(q); qp[k]+=1e-4; qm[k]-=1e-4
        fd.append((uhf(qp,dm_prev)[1].e_tot-uhf(qm,dm_prev)[1].e_tot)/2e-4)
    fci=ew.evaluate(q); s2=mf.spin_square()[0]
    water['geoms'].append(dict(name=f'r1_{r1:.2f}',q=list(q),c=c.tolist(),dc=dc.tolist(),givens=flat,E_state=E_state,grad_state=G.tolist(),
        E_UHF=float(mf.e_tot),grad_UHF_fd=fd,S2=float(s2),E_RHF=float(mfr.e_tot),E_FCI=float(fci['E']),grad_FCI=fci['grad'].tolist(),expP_state=ev.tolist()))
    print(f'r1={r1:.2f}  E_state-E_UHF={E_state-mf.e_tot:+.1e}  E_UHF-E_RHF={1e3*(mf.e_tot-mfr.e_tot):8.2f} mEh  <S2>={s2:.3f}  '
          f'|HF grad - FD|={np.max(np.abs(G-np.array(fd))):.1e}  nGivens={len(flat)}  E_UHF-E_FCI={1e3*(mf.e_tot-fci["E"]):.1f} mEh')
water['geoms'].sort(key=lambda g:g['q'][0])
json.dump(water,open('../inputs/water_inputs_uhf.json','w')); print('written')
