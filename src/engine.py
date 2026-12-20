"""Emulated quantum data engine for H2O/STO-3G (14 qubits, Jordan-Wigner).
Energy E(q) and internal-coordinate gradients dE/dq from ONE finite-shot measurement record.
q = (r1 [A], r2 [A], theta [rad]).  Lowdin-orthonormalised AO basis => H(q) = sum_P c_P(q) P, dE/dq = <dH/dq>."""
import numpy as np, itertools, time, pickle, os
from pyscf import gto
import openfermion as of
NORB=7; NQ=14; NEL=10; DIM=2**NQ
def geom(q):
    r1,r2,th=q
    return [['O',(0.,0.,0.)],['H',(r1,0.,0.)],['H',(r2*np.cos(th),r2*np.sin(th),0.)]]
def lowdin_integrals(q):
    mol=gto.M(atom=geom(q),basis='sto-3g',unit='Angstrom',verbose=0)
    S=mol.intor('int1e_ovlp'); h=mol.intor('int1e_kin')+mol.intor('int1e_nuc'); eri=mol.intor('int2e')
    w,U=np.linalg.eigh(S); X=U@np.diag(w**-0.5)@U.T
    h1=X.T@h@X; g=np.einsum('pi,qj,rk,sl,pqrs->ijkl',X,X,X,X,eri,optimize=True)
    return mol.energy_nuc(),h1,g
# ---- unique integral classes and their Pauli images (built once)
PAIRS=[(p,q) for p in range(NORB) for q in range(p,NORB)]
QUADS=[(a,b) for i,a in enumerate(PAIRS) for b in PAIRS[i:]]
def _fop_one(p,q):
    f=of.FermionOperator()
    for s in (0,1):
        f+=of.FermionOperator(((2*p+s,1),(2*q+s,0)),1.0)
        if p!=q: f+=of.FermionOperator(((2*q+s,1),(2*p+s,0)),1.0)
    return f
def _fop_two(pq,rs):
    # all index tuples equivalent to (pq|rs) under 8-fold symmetry; H2 = 1/2 sum (pq|rs) a+_p,s a+_r,t a_s,t a_q,s
    (p,q),(r,s)=pq,rs; eq=set()
    for a,b in ((p,q),(q,p)):
        for c,d in ((r,s),(s,r)):
            eq.add((a,b,c,d)); eq.add((c,d,a,b))
    f=of.FermionOperator()
    for (a,b,c,d) in eq:
        for s1 in (0,1):
            for s2 in (0,1):
                i,j,k,l=2*a+s1,2*c+s2,2*d+s2,2*b+s1
                if i==j or k==l: continue
                f+=of.FermionOperator(((i,1),(j,1),(k,0),(l,0)),0.5)
    return f
def build_map(cache='pauli_map.pkl'):
    if os.path.exists(cache): return pickle.load(open(cache,'rb'))
    cols=[]; keys={}
    for (p,q) in PAIRS: cols.append(of.jordan_wigner(_fop_one(p,q)).terms)
    for (pq,rs) in QUADS: cols.append(of.jordan_wigner(_fop_two(pq,rs)).terms)
    for t in cols:
        for k in t:
            if k not in keys: keys[k]=len(keys)
    A=np.zeros((len(keys),len(cols)))
    for j,t in enumerate(cols):
        for k,v in t.items():
            assert abs(v.imag)<1e-12; A[keys[k],j]+=v.real
    plist=[None]*len(keys)
    for k,i in keys.items(): plist[i]=k
    out=dict(A=A,paulis=plist); pickle.dump(out,open(cache,'wb')); return out
def integral_vector(h1,g):
    v=[h1[p,q] for (p,q) in PAIRS]+[g[a[0],a[1],b[0],b[1]] for (a,b) in QUADS]
    return np.array(v)
# ---- N=10, Sz=0 subspace and sparse Pauli action
import scipy.sparse as sp
def _bit(b,j): return (b>>(NQ-1-j))&1
SUB=np.array([b for b in range(DIM) if bin(b).count('1')==NEL and sum(_bit(b,j) for j in range(0,NQ,2))==NEL//2])
POS=-np.ones(DIM,dtype=np.int64); POS[SUB]=np.arange(len(SUB)); NS=len(SUB)
def pauli_masks(p):
    x=z=0; ny=0
    for (j,op) in p:
        m=1<<(NQ-1-j)
        if op in 'XY': x|=m
        if op in 'YZ': z|=m
        if op=='Y': ny+=1
    return x,z,ny
def build_sub_action(paulis):
    rows=[];cols=[];vals=[]
    for k,p in enumerate(paulis):
        x,z,ny=pauli_masks(p)
        for i,b in enumerate(SUB):
            b2=b^x; i2=POS[b2]
            if i2<0: continue
            # P = prod over qubits; with Y = i X Z  -> phase = i^ny * (-1)^{popcount(b & z)}
            ph=(1j)**ny*(-1)**bin(b&z).count('1')
            assert abs(ph.imag)<1e-12
            rows.append(i2*NS+i); cols.append(k); vals.append(ph.real)
    return sp.csr_matrix((vals,(rows,cols)),shape=(NS*NS,len(paulis)))
def qwc_groups(paulis,order):
    groups=[]; gops=[]
    for k in order:
        p=dict(paulis[k])
        if not p: continue
        for gi,ops in enumerate(gops):
            if all(ops.get(j,o)==o for j,o in p.items()):
                groups[gi].append(k); ops.update(p); break
        else:
            groups.append([k]); gops.append(dict(p))
    return groups,gops
# ---- geometry evaluation and finite-shot sampling
class Engine:
    def __init__(self):
        M=build_map(); self.A=M['A']; self.P=M['paulis']; self.Msub=build_sub_action(self.P)
        rng=np.random.default_rng(123); qs=[sample_domain(rng) for _ in range(12)]
        acc=np.zeros(len(self.P))
        for q in qs:
            c,dc=self.coeffs(q); acc+=np.abs(c)+np.abs(dc).sum(0)*0.1
        acc[0]=0
        keep=np.where(acc>1e-9)[0]; order=keep[np.argsort(-acc[keep])]
        self.groups,self.gops=qwc_groups(self.P,order)
        self.zmask=np.array([pauli_masks(self.P[k])[0]|pauli_masks(self.P[k])[1] for k in range(len(self.P))])
        b=np.arange(DIM)
        self.gsign=[np.array([1.0-2.0*(np.bitwise_count(b & int(self.zmask[k])).astype(np.int64)&1) for k in g],dtype=np.float64) for g in self.groups]
    def coeffs(self,q,h=1e-4):
        def cvec(qq):
            en,h1,g=lowdin_integrals(qq); c=self.A@integral_vector(h1,g); c[0]+=en; return c
        c=cvec(q); dc=[]
        for k in range(3):
            qp=list(q); qm=list(q); qp[k]+=h; qm[k]-=h; dc.append((cvec(qp)-cvec(qm))/(2*h))
        return c,np.array(dc)
    def ground(self,c):
        w,V=np.linalg.eigh((self.Msub@c).reshape(NS,NS)); return w[0],V[:,0],w[1]-w[0]
    def evaluate(self,q,levels=(),seed=0,need_probs=True):
        c,dc=self.coeffs(q); E,psi,gap=self.ground(c)
        expP=self.Msub.T@np.outer(psi,psi).ravel()
        grad=dc@expP
        out=dict(q=np.array(q),E=E,grad=grad,gap=gap,c=c,dc=dc,expP=expP)
        if not levels: return out
        coef=np.vstack([c,dc])            # 4 x nP  (row 0 energy, rows 1-3 gradient)
        v=np.zeros(DIM,complex); v[SUB]=psi
        Hd=np.array([[1,1],[1,-1]])/np.sqrt(2); Sd=np.diag([1,-1j])
        Ug={'X':Hd,'Y':Hd@Sd,'Z':None}
        w=np.array([np.abs(c[g]).sum() for g in self.groups]); f=w/w.sum()
        rng=np.random.default_rng(seed)
        mean_g=[];Vg=[];probs=[];Ovec=[]
        for gi,g in enumerate(self.groups):
            st=v.reshape((2,)*NQ)
            for j,op in self.gops[gi].items():
                U=Ug[op]
                if U is not None: st=np.moveaxis(np.tensordot(U,st,axes=([1],[j])),0,j)
            p=np.abs(st.ravel())**2; p/=p.sum()
            O=coef[:,g]@self.gsign[gi]     # 4 x DIM
            m=O@p; V=(O*p)@O.T-np.outer(m,m)
            mean_g.append(m); Vg.append(V); probs.append(p); Ovec.append(O)
        Vg=np.array(Vg)
        out['percov']=np.einsum('gij,g->ij',Vg,1/f)          # per-shot covariance with energy-weighted allocation
        out['est']={}
        for M in levels:
            n=np.maximum(1,np.floor(M*f+rng.random(len(f))).astype(int))
            est=coef[:,0].copy()          # identity term: exact, no shots
            cov=np.zeros((4,4))
            for gi in range(len(self.groups)):
                cnt=rng.multinomial(n[gi],probs[gi])
                O=Ovec[gi]; mu=O@cnt/n[gi]; est+=mu
                if n[gi]>1:
                    S=(O*cnt)@O.T/n[gi]-np.outer(mu,mu); cov+=S*n[gi]/(n[gi]-1)/n[gi]
            out['est'][M]=dict(E=est[0],grad=est[1:],cov=cov,shots=int(n.sum()))
        return out
def sample_domain(rng,lo=(0.80,0.80,np.deg2rad(85.)),hi=(1.80,1.80,np.deg2rad(135.))):
    return tuple(rng.uniform(lo,hi))
