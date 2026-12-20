
"""nh3.py - NH3/STO-3G: 8 spatial orbitals, 16 qubits, 10 electrons; internal coordinates q=(r1,r2,r3,t12,t13,t23) [A, rad]."""
import numpy as np, itertools
def cart(q):
    r1,r2,r3,t12,t13,t23=q
    u1=np.array([0.,0.,1.]); u2=np.array([np.sin(t12),0.,np.cos(t12)])
    c=np.cos(t13); a=(np.cos(t23)-np.cos(t13)*np.cos(t12))/np.sin(t12); b=np.sqrt(max(1-a*a-c*c,0.))
    u3=np.array([a,b,c])
    return np.array([[0.,0.,0.],r1*u1,r2*u2,r3*u3])
def geom(q):
    x=cart(q); return [['N',tuple(x[0])],['H',tuple(x[1])],['H',tuple(x[2])],['H',tuple(x[3])]]
def q_of_x(x):
    v=[x[i]-x[0] for i in (1,2,3)]; r=[np.linalg.norm(u) for u in v]
    ang=lambda i,j: np.arccos(np.clip(v[i]@v[j]/(r[i]*r[j]),-1,1))
    return np.array([r[0],r[1],r[2],ang(0,1),ang(0,2),ang(1,2)])
def jac(q,h=1e-6):
    x=cart(q); J=np.zeros((6,12))
    for k in range(12):
        xp=x.copy().ravel(); xm=x.copy().ravel(); xp[k]+=h; xm[k]-=h
        J[:,k]=(q_of_x(xp.reshape(4,3))-q_of_x(xm.reshape(4,3)))/(2*h)
    return J
LO=np.array([0.85,0.85,0.85]+[np.deg2rad(92.)]*3); HI=np.array([1.65,1.65,1.65]+[np.deg2rad(116.)]*3)
def sample(rng): return rng.uniform(LO,HI)
PAIRIDX={(0,1):3,(0,2):4,(1,2):5}
def perm_mats():
    Ps=[]
    for pi in itertools.permutations(range(3)):
        P=np.zeros((6,6))
        for i in range(3): P[i,pi[i]]=1
        for (i,j),k in PAIRIDX.items():
            a,b=sorted((pi[i],pi[j])); P[k,PAIRIDX[(a,b)]]=1
        Ps.append(P)
    return Ps
