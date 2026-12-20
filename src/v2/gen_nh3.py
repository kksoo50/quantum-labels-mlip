
"""gen_nh3.py - exact NH3 labels (300 test) and finite-shot label covariances (1,200 training geometries),
QWC grouping with energy-weight allocation (as for water in the Letter); FC grouping with variance-optimal allocation for a subset."""
import sys, time, pickle, numpy as np, multiprocessing as mp
sys.path.insert(0, 'src/v2'); import qlab, nh3
from pyscf import gto, scf, cc
LEVELS=(1e5,3e5,1e6,3e6,1e7,3e7,1e8)
A = qlab.Molecule('nh3', nh3.geom, 8, 10, 6)
rng = np.random.default_rng(123); refs = [nh3.sample(rng) for _ in range(12)]
acc = np.zeros(A.nP)
for q in refs:
    c, dc = A.coeffs(q); acc += np.abs(c)+np.abs(dc).sum(0)*0.1
acc[0] = 0; keep = np.where(acc > 1e-9)[0]; order = keep[np.argsort(-acc[keep])]
gq = qlab.group(A, order, 'qwc'); TQ = qlab.pair_tables(A, gq)
gf = qlab.group(A, order, 'fc'); TF = qlab.pair_tables(A, gf)
VF = []
for q in refs:
    o = A.evaluate(q, need_psi=True); Wt = np.vstack([o['c'], o['dc']])
    VF.append(qlab.group_covs(A, TF, Wt, o['psi'], o['ep'])[:, 0, 0])
fFopt = np.sqrt(np.maximum(np.array(VF), 0)).mean(0); fFopt /= fFopt.sum()
def ccsdt(q):
    try:
        mol = gto.M(atom=nh3.geom(q), basis='sto-3g', unit='Angstrom', verbose=0); mf = scf.RHF(mol); mf.conv_tol = 1e-10; mf.kernel()
        mc = cc.CCSD(mf); mc.conv_tol = 1e-9; mc.max_cycle = 300; mc.kernel(); et = mc.ccsd_t()
        return dict(RHF=mf.e_tot, CCSD=mc.e_tot, CCSD_T=mc.e_tot+et, conv=bool(mc.converged))
    except Exception as e:
        return dict(RHF=np.nan, CCSD=np.nan, CCSD_T=np.nan, conv=False)
def job_test(q):
    o = A.evaluate(q); o['classical'] = ccsdt(q); o['J'] = nh3.jac(q); return o
def job_pool(args):
    q, do_fc = args
    o = A.evaluate(q, need_psi=True); Wt = np.vstack([o['c'], o['dc']]); c = o['c']
    CQ = qlab.group_covs(A, TQ, Wt, o['psi'], o['ep'])
    w = np.array([np.abs(c[g]).sum() for g in gq]); f = w/w.sum()
    r = dict(q=np.array(q), E=o['E'], grad=o['grad'], gap=o['gap'], c0=o['c0'], dc0=o['dc0'])
    r['percov'] = {'S0': np.einsum('gij,g->ij', CQ, 1/f)}
    r['lab'] = {'S0': {M: (np.einsum('gij,g->ij', CQ, 1/np.maximum(1., M*f)), float(np.maximum(1., M*f).sum())) for M in LEVELS}}
    if do_fc:
        CF = qlab.group_covs(A, TF, Wt, o['psi'], o['ep'])
        r['percov']['S2'] = np.einsum('gij,g->ij', CF, 1/fFopt)
    return r
if __name__ == '__main__':
    t = time.time(); rng = np.random.default_rng(2026)
    test = [nh3.sample(rng) for _ in range(300)]; pool = [nh3.sample(rng) for _ in range(1200)]
    print('groups: QWC', len(gq), 'FC', len(gf), '| pairs QWC', len(TQ['a']), 'FC', len(TF['a']), flush=True)
    with mp.get_context('fork').Pool(2) as P:
        T = P.map(job_test, test, chunksize=10)
        print('test done', round(time.time()-t, 1), flush=True)
        R = P.map(job_pool, [(q, i < 100) for i, q in enumerate(pool)], chunksize=10)
    meta = dict(groups_qwc=gq, groups_fc=gf, f_fc_opt=fFopt, order=order, levels=LEVELS, nP=A.nP)
    pickle.dump(dict(meta=meta, test=T, pool=R), open('data/v2/nh3_labels.pkl', 'wb'))
    print('done', round(time.time()-t, 1), 's', flush=True)
