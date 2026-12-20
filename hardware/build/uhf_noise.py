import json, numpy as np, sys
sys.path.insert(0,'.')
import qpilot as Q, config as C
from qiskit.quantum_info import Statevector
W=Q.load('water') if False else None
D=json.load(open('inputs/water_inputs_uhf.json'))
import qpilot
data=dict(D); data['groups']=D['groups']
out={}
for g in D['geoms']:
    sh=Q.allocate(g['c'],D['groups'],200000,C.WATER_MIN_SHOTS_PER_SETTING)
    qc0=Q.water_state_circuit(g['givens']); cl=[]
    for ops,n in zip(D['gops'],sh):
        qc=qc0.copy(); Q.add_basis_change(qc,ops)
        cl.append({k:v*n for k,v in Statevector(qc).probabilities_dict().items() if v>1e-15})
    r=Q.estimate(cl,D,g)
    sd=np.sqrt(np.diag(r['cov']))
    out[g['name']]=dict(cov=np.array(r['cov']).tolist(),sdE=sd[0],sdG=sd[1:].tolist(),sigma1=r['sigma1'],dE=r['E']-g['E_state'])
    print(g['name'],'sd E %.1f mEh'%(1e3*sd[0]),' sd dE/dr1 %.1f mEh/A'%(1e3*sd[1]),' sigma1 %.3f'%r['sigma1'],' bias check %.1e'%(r['E']-g['E_state']))
json.dump(out,open('build/uhf_noise_200k.json','w'))
