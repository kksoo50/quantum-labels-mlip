"""Exact Pauli expectation values, coefficients and shot covariances (raw and readout-corrected estimators) for the
1,200 water pool geometries, for the realistic-noise study (SI Section S16)."""
import sys, pickle, time, numpy as np, multiprocessing as mp
sys.path.insert(0, 'src/v2'); import qlab, noise_model as nm
def geom_w(q):
    r1, r2, th = q
    return [['O', (0., 0., 0.)], ['H', (r1, 0., 0.)], ['H', (r2*np.cos(th), r2*np.sin(th), 0.)]]
W = qlab.Molecule('water', geom_w, 7, 10, 3)
D = pickle.load(open('data/v2/water_schemes.pkl', 'rb')); gq = D['meta']['groups_qwc']
TQ = qlab.pair_tables(W, gq)
FRO = nm.readout_fid(W.xs, W.zs)
def job(q):
    o = W.evaluate(q, need_psi=True); c = o['c']; Wt = np.vstack([o['c'], o['dc']])
    wQ = np.array([np.abs(c[g]).sum() for g in gq]); wQ /= wQ.sum()
    C = qlab.group_covs(W, TQ, Wt, o['psi'], o['ep']); Cr = qlab.group_covs(W, TQ, Wt / FRO, o['psi'], o['ep'])
    return dict(q=np.array(q), E=o['E'], grad=o['grad'], ep=o['ep'].astype(np.float32), c=c, dc=o['dc'],
                percov=np.einsum('gij,g->ij', C, 1 / wQ), percov_ro=np.einsum('gij,g->ij', Cr, 1 / wQ))
if __name__ == '__main__':
    qs = [p['q'] for p in D['pool']]; t = time.time()
    with mp.get_context('fork').Pool(2) as pool: R = pool.map(job, qs, chunksize=20)
    pickle.dump(dict(pool=R, readout=nm.READOUT), open('data/v2/noise_pool.pkl', 'wb'))
    print('done', len(R), round(time.time() - t, 1), 's')
