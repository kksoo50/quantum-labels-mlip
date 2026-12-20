"""Tapered (1-qubit) H2/STO-3G: the exact ground state lies in a 2-dim symmetry block (ionic, covalent singlet)."""
import json, numpy as np
H=json.load(open('../inputs/h2_inputs.json')); P=H['paulis']
I2=np.eye(2); M={'X':np.array([[0,1],[1,0]]),'Y':np.array([[0,-1j],[1j,0]]),'Z':np.diag([1.,-1.])}
def mat(p):
    ops=[I2]*4
    for j,o in p: ops[j]=M[o]
    out=np.array([[1.]])
    for q in (3,2,1,0): out=np.kron(out,ops[q])      # qubit 0 = least significant bit
    return out
PM=[mat(p) for p in P]
def idx(occ): return sum(1<<q for q in occ)
# up electron on A or B -> qubit 0 or 2; down electron on A or B -> qubit 1 or 3
e={ (x,y): idx([2 if x else 0, 3 if y else 1]) for x in (0,1) for y in (0,1)}
out=dict(nq=1, paulis=[[],[[0,'Z']],[[0,'X']]], groups=[[1],[2]], gops=['Z','X'], geoms=[], test=[])
def block(R_c,R_dc,amp):
    Hm=sum(c*m for c,m in zip(R_c,PM)); dH=sum(c*m for c,m in zip(R_dc,PM))
    a=dict(zip([(0,0),(0,1),(1,0),(1,1)],amp))
    u1=np.zeros(16); u2=np.zeros(16)
    u1[e[0,0]]=np.sign(a[0,0]) or 1; u1[e[1,1]]=np.sign(a[1,1]) or 1; u2[e[0,1]]=np.sign(a[0,1]) or 1; u2[e[1,0]]=np.sign(a[1,0]) or 1
    B=np.column_stack([u1,u2])/np.sqrt(2)
    return np.real(B.T@Hm@B), np.real(B.T@dH@B), Hm
ref=None
for g in H['geoms']:
    h,dh,Hm=block(g['c'],g['dc'],g['amp'])
    if ref is None: ref=g['amp']
    w,v=np.linalg.eigh(h); E=w[0]; vec=v[:,0]*np.sign(v[0,0]) ; dE=vec@dh@vec
    g0,g1,g2=(h[0,0]+h[1,1])/2,(h[0,0]-h[1,1])/2,h[0,1]
    d0,d1,d2=(dh[0,0]+dh[1,1])/2,(dh[0,0]-dh[1,1])/2,dh[0,1]
    theta=2*np.arctan2(vec[1],vec[0])               # Ry(theta)|0> = cos(theta/2)|0> + sin(theta/2)|1>
    fullE=np.linalg.eigvalsh(Hm)[0]
    assert abs(E-g['E'])<1e-10 and abs(dE-g['dE'])<1e-8, (g['R'],E-g['E'],dE-g['dE'])
    out['geoms'].append(dict(R=g['R'],c=[g0,g1,g2],dc=[d0,d1,d2],E=float(E),dE=float(dE),theta=float(theta),
                             expP=[1.0,float(np.cos(theta)),float(np.sin(theta))]))
out['test']=H['test']
for g in out['geoms']: assert abs(np.dot(g['c'],g['expP'])-g['E'])<1e-12
json.dump(out,open('../inputs/h2q1_inputs.json','w'))
print('ok: 1-qubit energies and Hellmann-Feynman gradients equal the 4-qubit exact values at all',len(out['geoms']),'geometries')
print('example R=%.3f: c=%s theta=%.3f'%(out['geoms'][5]['R'],np.round(out['geoms'][5]['c'],4),out['geoms'][5]['theta']))
