import sys; sys.path.insert(0,'/home/claude/ibm_pilot')
import numpy as np, qpilot as Q
from qiskit.quantum_info import Statevector
from qiskit import QuantumCircuit
def counts_from(prep, ops, N=10**9):
    qc=prep.copy(); Q.add_basis_change(qc, ops)
    p=Statevector(qc).probabilities_dict()
    return {k: v*N for k,v in p.items() if v>1e-15}
for name in ('h2','water'):
    D=Q.load(name); worst=0
    for g in D['geoms']:
        prep=Q.h2_state_circuit(g['amp']) if name=='h2' else Q.water_state_circuit(g['givens'])
        cl=[counts_from(prep,ops) for ops in D['gops']]
        r=Q.estimate(cl,D,g)
        Eref=g['E'] if name=='h2' else g['E_state']; Gref=[g['dE']] if name=='h2' else g['grad_state']
        dE=abs(r['E']-Eref); dG=np.max(np.abs(np.array(r['grad'])-np.array(Gref))); worst=max(worst,dE,dG)
        if name=='water' or g['R'] in (0.5,0.7368,2.0): print(name, g.get('R',g.get('name')), 'E %.8f ref %.8f'%(r['E'],Eref), 'grad',np.round(r['grad'],6),'ref',np.round(Gref,6),'sigma1 %.3f'%r['sigma1'])
    print(name,'worst deviation',worst)
