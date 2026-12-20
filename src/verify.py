"""Independent checks of the computations (does not rerun the study)."""
import json,pickle,time,numpy as np
from pyscf import gto,scf,mp,cc,fci
BOHR=0.52917721092
out={}
# ---- V1 external benchmarks (published outputs of other programs)
def classical(atom,unit):
    mol=gto.M(atom=atom,basis='sto-3g',unit=unit,verbose=0); mf=scf.RHF(mol); mf.conv_tol=1e-12; mf.kernel()
    m=mp.MP2(mf).run(); c=cc.CCSD(mf); c.conv_tol=1e-11; c.kernel(); et=c.ccsd_t()
    return dict(Enuc=mol.energy_nuc(),SCF=mf.e_tot,MP2corr=m.e_corr,MP2=m.e_tot,CCSDcorr=c.e_corr,CCSD=c.e_tot,T=et)
psi4=classical('O; H 1 0.99; H 1 0.99 2 106.0','Angstrom')
ref_psi4=dict(Enuc=8.887006225878341,SCF=-74.96432876668038,MP2corr=-0.038049938742979,MP2=-75.002378705423325,CCSDcorr=-0.053429411460734,CCSD=-75.017758178141094)
out['psi4_1.2.1_water_sto3g']={k:dict(ours=psi4[k],reference=v,diff=psi4[k]-v) for k,v in ref_psi4.items()}
crw=classical([['O',(0.0,-0.143225816552,0.0)],['H',(1.638036840407,1.136548822547,0.0)],['H',(-1.638036840407,1.136548822547,0.0)]],'Bohr')
ref_crw=dict(SCF=-74.942079928192,MP2corr=-0.049149636120,CCSDcorr=-0.070680088376)
out['crawdad_water_sto3g']={k:dict(ours=crw[k],reference=v,diff=crw[k]-v) for k,v in ref_crw.items()}
out['crawdad_water_sto3g']['(T)_ours']=crw['T']
# ---- V2 independent FCI route (canonical RHF orbitals, PySCF FCI) vs stored data for all 300 test geometries
from engine import geom
T=pickle.load(open('data/test.pkl','rb')); d=[]; t0=time.time()
def fci_energy(q):
    mol=gto.M(atom=geom(q),basis='sto-3g',unit='Angstrom',verbose=0); mf=scf.RHF(mol); mf.conv_tol=1e-12; mf.kernel()
    return fci.FCI(mf).kernel()[0]
for t in T: d.append(fci_energy(t['q'])-t['E'])
d=np.array(d); out['fci_independent_route_300_test']=dict(max_abs_diff_Eh=float(np.abs(d).max()),rms_Eh=float(np.sqrt(np.mean(d**2))),sec=time.time()-t0)
# ---- V3 FD gradients of independent FCI vs stored exact gradients (25 test geometries)
g=[]
for t in T[:25]:
    fd=[]
    for k in range(3):
        h=1e-4; qp=np.array(t['q']); qm=qp.copy(); qp[k]+=h; qm[k]-=h; fd.append((fci_energy(qp)-fci_energy(qm))/(2*h))
    g.append(np.array(fd)-t['grad'])
g=np.array(g); out['fci_fd_gradient_25_test']=dict(max_abs_diff=float(np.abs(g).max()),units='Eh/A and Eh/rad')
# ---- V4 OpenFermion standard pipeline (canonical MOs, its own JW), sparse diagonalization in N=10 sector
import openfermion as of
from openfermion.ops.representations import get_active_space_integrals
def of_energy(q):
    mol=gto.M(atom=geom(q),basis='sto-3g',unit='Angstrom',verbose=0); mf=scf.RHF(mol); mf.conv_tol=1e-12; mf.kernel()
    C=mf.mo_coeff; h1=C.T@mf.get_hcore()@C; eri=mol.ao2mo(C,aosym=1).reshape([7]*4)
    two=np.asarray(eri.transpose(0,2,3,1),order='C')
    o1,o2=of.chem.molecular_data.spinorb_from_spatial(h1,two)
    H=of.InteractionOperator(mol.energy_nuc(),o1,0.5*o2)
    sp=of.get_sparse_operator(of.jordan_wigner(H),n_qubits=14)
    w,_=of.linalg.jw_number_restrict_operator(sp,10,14),None
    import scipy.sparse.linalg as sla
    return sla.eigsh(w,k=1,which='SA')[0][0]
e4=[of_energy(t['q'])-t['E'] for t in T[:5]]
out['openfermion_pipeline_5_test']=dict(max_abs_diff_Eh=float(np.max(np.abs(e4))))
json.dump(out,open('results/verify.json','w'),indent=1)
print(json.dumps(out,indent=1))
