"""sigma1 (exact ground state, QWC settings, allocation f ~ sum|c|) and Pauli one-norm lambda for STO-3G molecules,
Lowdin basis + Jordan-Wigner, as in the Letter. sigma1^2 = sum_g V_g/f_g, V_g = sum_{P,Q in g} c_P c_Q (<PQ> - <P><Q>)."""
import numpy as np, itertools, time, json, sys, pickle
from pyscf import gto
import openfermion as of
import scipy.sparse as sp, scipy.sparse.linalg as sla
MOLS={
 'H2':  ([['H',(0,0,0)],['H',(0,0,0.741)]],0),
 'LiH': ([['Li',(0,0,0)],['H',(0,0,1.595)]],0),
 'HF':  ([['F',(0,0,0)],['H',(0,0,0.917)]],0),
 'H2O': ([['O',(0,0,0)],['H',(0.958,0,0)],['H',(0.958*np.cos(np.deg2rad(104.5)),0.958*np.sin(np.deg2rad(104.5)),0)]],0),
 'NH3': None, 'CH4': None,
 'N2':  ([['N',(0,0,0)],['N',(0,0,1.098)]],0),
 'C2H4':([['C',(0,0,0.6695)],['C',(0,0,-0.6695)],['H',(0,0.9289,1.2321)],['H',(0,-0.9289,1.2321)],['H',(0,0.9289,-1.2321)],['H',(0,-0.9289,-1.2321)]],0),
 'C2H6':([['C',(0,0,0.7680)],['C',(0,0,-0.7680)]]+[['H',(1.0192*np.cos(a),1.0192*np.sin(a),1.1573*s)] for s in (1,-1) for a in ((np.deg2rad(0+60*(s<0)+120*k)) for k in range(3))],0),
}
def nh3():
    r=1.012; th=np.deg2rad(106.7); 
    # three bonds with equal pairwise angle th
    G=np.full((3,3),np.cos(th)); np.fill_diagonal(G,1); L=np.linalg.cholesky(G)
    return [['N',(0,0,0)]]+[['H',tuple(r*L[i])] for i in range(3)]
def ch4():
    a=1.087/np.sqrt(3); return [['C',(0,0,0)]]+[['H',(a*s1,a*s2,a*s1*s2)] for s1,s2 in ((1,1),(1,-1),(-1,1),(-1,-1))]
MOLS['NH3']=(nh3(),0); MOLS['CH4']=(ch4(),0)
for n in range(2,21,2): MOLS[f'H{n}chain']=([['H',(0,0,1.0*i)] for i in range(n)],0)
def lowdin(atom):
    mol=gto.M(atom=atom,basis='sto-3g',unit='Angstrom',verbose=0)
    S=mol.intor('int1e_ovlp'); h=mol.intor('int1e_kin')+mol.intor('int1e_nuc'); eri=mol.intor('int2e')
    w,U=np.linalg.eigh(S); X=U@np.diag(w**-0.5)@U.T
    return mol, mol.energy_nuc(), X.T@h@X, np.einsum('pi,qj,rk,sl,pqrs->ijkl',X,X,X,X,eri,optimize=True)
def qubit_ham(en,h1,g):
    n=h1.shape[0]; ns=2*n
    h1s=np.kron(h1,np.eye(2))      # interleaved spin: index 2p+s
    g2=np.zeros((ns,ns,ns,ns))
    gs=np.einsum('prqs->pqsr',g)   # physicist <pq|sr> = (pr|qs)
    for a in (0,1):
        for b in (0,1):
            g2[a::2,b::2,b::2,a::2]=gs
    io=of.InteractionOperator(en,h1s,0.5*g2)
    Q=of.jordan_wigner(of.get_fermion_operator(io)); Q.compress(1e-12)
    return {k:float(np.real(v)) for k,v in Q.terms.items()}
def qwc(paulis):
    groups=[];gops=[]
    for k,p in enumerate(paulis):
        d=dict(p)
        for gi,ops in enumerate(gops):
            if all(ops.get(j,o)==o for j,o in d.items()): groups[gi].append(k); ops.update(d); break
        else: groups.append([k]); gops.append(dict(d))
    return groups
def masks(p,NQ):
    x=z=0;ny=0
    for j,o in p:
        m=1<<(NQ-1-j)
        if o in 'XY': x|=m
        if o in 'YZ': z|=m
        if o=='Y': ny+=1
    return x,z,ny
def bc(a): return np.bitwise_count(np.asarray(a).astype(np.uint64)).astype(np.int64)
def analyse(name,exact=True):
    atom,_=MOLS[name]; t0=time.time()
    mol,en,h1,g=lowdin(atom); norb=h1.shape[0]; NQ=2*norb; nel=mol.nelectron
    H=qubit_ham(en,h1,g); cI=H.pop((),0.0)
    H={k:v for k,v in H.items() if abs(v)>1e-12}
    keys=sorted(H,key=lambda k:-abs(H[k])); c=np.array([H[k] for k in keys])
    lam=float(np.abs(c).sum()); groups=qwc(keys)
    out=dict(mol=name,norb=norb,qubits=NQ,nel=nel,nP=len(keys),settings=len(groups),lam=lam,cI=cI)
    if not exact: out['sec']=time.time()-t0; return out
    # determinant subspace (N, Sz=0) in JW bit order, qubit 0 = leftmost bit
    allb=np.arange(2**NQ,dtype=np.int64); up=int(sum(1<<(NQ-1-j) for j in range(0,NQ,2)))
    SUB=allb[(bc(allb)==nel)&(bc(allb&up)==nel//2)]; POS=-np.ones(2**NQ,dtype=np.int64); POS[SUB]=np.arange(len(SUB)); NS=len(SUB)
    def act(p):   # returns (src,dst,phase) restricted to subspace
        x,z,ny=masks(p,NQ); dst=POS[SUB^x]; ok=dst>=0; src=np.nonzero(ok)[0]; dst=dst[ok]
        ph=np.real((1j)**ny)*(1-2*(bc(SUB[src]&z)&1)); return src,dst,ph
    rows=[];cols=[];vals=[]
    bym={}
    for k,p in enumerate(keys): bym.setdefault(masks(p,NQ)[0],[]).append(k)
    for x,ks in bym.items():
        dst=POS[SUB^x]; ok=dst>=0; src=np.nonzero(ok)[0]; dst=dst[ok]
        if len(src)==0: continue
        d=np.zeros(len(src))
        for k in ks:
            _,z,ny=masks(keys[k],NQ); d+=c[k]*np.real((1j)**ny)*(1-2*(bc(SUB[src]&z)&1))
        rows.append(dst); cols.append(src); vals.append(d)
    Hs=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NS,NS))
    w,V=sla.eigsh(Hs,k=1,which='SA',tol=1e-10); psi=V[:,0]; E=w[0]+cI
    def ev(p):
        src,dst,ph=act(p); return float(ph@(psi[dst]*psi[src]))
    evs=np.array([ev(p) for p in keys])
    f=np.array([np.abs(c[gg]).sum() for gg in groups]); f/=f.sum()
    p2=psi**2; s2=0.0; Vlist=[]
    for gi,gg in enumerate(groups):
        if all(o=='Z' for k in gg for _,o in keys[k]):          # all-Z setting: exact diagonal distribution
            par=np.array([1-2*(bc(SUB&masks(keys[k],NQ)[1])&1) for k in gg],float); O=c[gg]@par; Vg=float(p2@O**2-(p2@O)**2)
        else:
            Vg=0.0
            for i,a in enumerate(gg):
                for j,b in enumerate(gg):
                    if j<i: continue
                    da=dict(keys[a]); db=dict(keys[b]); prod=tuple(sorted(((q,o) for q,o in {**da,**db}.items() if not (q in da and q in db)),key=lambda t:t[0]))
                    cov=(ev(prod) if prod else 1.0)-evs[a]*evs[b]
                    Vg+=(1 if i==j else 2)*c[a]*c[b]*cov
        if f[gi]>0: s2+=Vg/f[gi]
        Vlist.append(Vg)
    out.update(E=float(E),sigma1=float(np.sqrt(s2)),ratio=float(np.sqrt(s2)/lam),NS=int(NS),sec=time.time()-t0)
    return out
if __name__=='__main__':
    res=[]
    for name in sys.argv[2:]:
        ex=not name.endswith('*'); name=name.rstrip('*')
        r=analyse(name,exact=ex); print(json.dumps(r),flush=True); res.append(r)
        json.dump(res,open(sys.argv[1],'w'),indent=1)
