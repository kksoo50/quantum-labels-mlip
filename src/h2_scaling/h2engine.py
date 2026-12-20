"""H2/STO-3G version of the quantum-labels-mlip engine: 2 spatial orbitals, 4 qubits (JW), 2 electrons.
Same steps as the water engine: Lowdin basis, Pauli expansion H(R)=sum c_P(R) P, dE/dR=<dH/dR> (Hellmann-Feynman),
QWC settings, shot allocation proportional to sum|c| per setting, energy and gradient from one shot record."""
import numpy as np, itertools
from pyscf import gto, scf, fci
import openfermion as of
NQ=4; NORB=2; DIM=16
def mol(R): return gto.M(atom=[['H',(0,0,0)],['H',(0,0,R)]],basis='sto-3g',unit='Angstrom',verbose=0)
def lowdin(R):
    m=mol(R); S=m.intor('int1e_ovlp'); h=m.intor('int1e_kin')+m.intor('int1e_nuc'); eri=m.intor('int2e')
    w,U=np.linalg.eigh(S); X=U@np.diag(w**-0.5)@U.T
    h1=X.T@h@X; g=np.einsum('pi,qj,rk,sl,pqrs->ijkl',X,X,X,X,eri)
    return m.energy_nuc(),h1,g,S,X
def qubit_H(R):
    en,h1,g,_,_=lowdin(R)
    # spin-orbital integrals, interleaved ordering (qubit 2p = orbital p spin up, 2p+1 = spin down)
    n=2*NORB; h1s=np.zeros((n,n)); g2=np.zeros((n,n,n,n))
    for p in range(NORB):
        for q in range(NORB):
            for s in (0,1): h1s[2*p+s,2*q+s]=h1[p,q]
    for p,q,r,s in itertools.product(range(NORB),repeat=4):
        for a in (0,1):
            for b in (0,1):
                g2[2*p+a,2*q+b,2*s+b,2*r+a]=g[p,r,q,s]   # physicist <pq|sr> ordering for openfermion
    io=of.InteractionOperator(en,h1s,0.5*g2)
    Q=of.jordan_wigner(of.get_fermion_operator(io)); Q.compress(1e-12)
    return {k:float(np.real(v)) for k,v in Q.terms.items()}
def plabel(k):
    if not k: return 'I'
    return ''.join(f'{o}{j}' for j,o in k)
PAULIS=None
def coeffs(R,h=1e-4):
    global PAULIS
    c0=qubit_H(R); cp=qubit_H(R+h); cm=qubit_H(R-h)
    if PAULIS is None:
        keys=set(c0)|set(cp)|set(cm)
        PAULIS=sorted(keys,key=lambda k:(len(k),k))
    c=np.array([c0.get(k,0.) for k in PAULIS]); dc=np.array([(cp.get(k,0.)-cm.get(k,0.))/(2*h) for k in PAULIS])
    return c,dc
I2=np.eye(2); PX=np.array([[0,1],[1,0]]); PY=np.array([[0,-1j],[1j,0]]); PZ=np.diag([1.,-1])
MAT={'X':PX,'Y':PY,'Z':PZ}
def pmat(k):
    d=dict(k); M=np.array([[1.]])
    for j in range(NQ): M=np.kron(M,MAT.get(d.get(j,'I'),I2))
    return M
def basis_ok(b):  # N=2, Sz=0 ; qubit j is bit (NQ-1-j) of the integer (qubit 0 leftmost)
    bits=[(b>>(NQ-1-j))&1 for j in range(NQ)]
    return sum(bits)==2 and bits[0]+bits[2]==1
SUB=[b for b in range(DIM) if basis_ok(b)]
def ground(c):
    H=sum(ci*pmat(k) for ci,k in zip(c,PAULIS)).real
    Hs=H[np.ix_(SUB,SUB)]; w,V=np.linalg.eigh(Hs); psi=np.zeros(DIM); psi[SUB]=V[:,0]
    if psi[SUB[np.argmax(np.abs(V[:,0]))]]<0: psi=-psi
    return w[0],psi,w[1]-w[0],H
def expvals(psi): return np.array([psi@pmat(k).real@psi if True else 0 for k in PAULIS])
def qwc_groups(order):
    groups=[];gops=[]
    for k in order:
        p=dict(PAULIS[k])
        if not p: continue
        for gi,ops in enumerate(gops):
            if all(ops.get(j,o)==o for j,o in p.items()):
                groups[gi].append(k); ops.update(p); break
        else: groups.append([k]); gops.append(dict(p))
    return groups,gops
Hd=np.array([[1,1],[1,-1]])/np.sqrt(2); Sdag=np.diag([1,-1j]); ROT={'X':Hd,'Y':Hd@Sdag,'Z':I2}
def rotation(gop):
    U=np.array([[1.]])
    for j in range(NQ): U=np.kron(U,ROT[gop.get(j,'Z')])
    return U
def signs(k):
    """value (+1/-1) of string k for each of the 16 outcomes b (after rotation): (-1)^(parity of bits on its qubits)"""
    qs=[j for j,_ in PAULIS[k]]
    return np.array([(-1)**sum((b>>(NQ-1-j))&1 for j in qs) for b in range(DIM)],float)
class H2Engine:
    def __init__(self,Rref=(0.5,0.74,1.2,2.0)):
        coeffs(0.74)
        acc=np.zeros(len(PAULIS))
        for R in Rref:
            c,dc=coeffs(R); acc+=np.abs(c)+0.1*np.abs(dc)
        acc[0]=0; keep=[k for k in np.argsort(-acc) if acc[k]>1e-10]
        self.groups,self.gops=qwc_groups(keep)
        self.U=[rotation(g) for g in self.gops]
        self.sgn={k:signs(k) for k in range(len(PAULIS))}
    def evaluate(self,R,levels=(),seed=0,nmin=1):
        c,dc=coeffs(R); E,psi,gap,H=ground(c); ev=expvals(psi)
        out=dict(R=R,E=E,dE=float(dc@ev),gap=gap,c=c,dc=dc,ev=ev,psi=psi)
        coef=np.vstack([c,dc]); w=np.array([np.abs(c[g]).sum() for g in self.groups]); f=w/w.sum(); out['f']=f
        probs=[];Os=[];V=[]
        for gi,g in enumerate(self.groups):
            p=np.abs(self.U[gi]@psi)**2; p/=p.sum(); O=coef[:,g]@np.array([self.sgn[k] for k in g])
            m=O@p; V.append((O*p)@O.T-np.outer(m,m)); probs.append(p); Os.append(O)
        out['probs']=probs; out['Vg']=np.array(V)
        out['percov']=np.einsum('gij,g->ij',out['Vg'],1/f)
        rng=np.random.default_rng(seed); out['est']={}
        for M in levels:
            n=np.maximum(nmin,np.floor(M*f+rng.random(len(f))).astype(int)); est=coef[:,0].copy(); cov=np.zeros((2,2))
            for gi in range(len(self.groups)):
                cnt=rng.multinomial(n[gi],probs[gi]); mu=Os[gi]@cnt/n[gi]; est+=mu
                if n[gi]>1: S=(Os[gi]*cnt)@Os[gi].T/n[gi]-np.outer(mu,mu); cov+=S/(n[gi]-1)
            out['est'][M]=dict(E=est[0],dE=est[1],cov=cov,shots=int(n.sum()))
        return out
def fci_energy(R):
    m=mol(R); mf=scf.RHF(m).run(); return fci.FCI(mf).kernel()[0]
