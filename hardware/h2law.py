"""Labels, Gaussian-process error and the shot-budget (subsampling) test for H2, from saved counts.
Works for the 4-qubit (h2) and the 1-qubit tapered (h2q1) data."""
import math
import numpy as np
import qpilot as Q
from gp1d import GP1

def labels(D, counts):
    """Raw and readout-corrected (E, dE/dR, 2x2 covariance) for every geometry. counts: label circuits + 2 calibrations."""
    nq = D['nq']; ng = len(D['groups'])
    U, err = Q.readout_weights(counts[-2:], nq)
    rows = []
    for i, g in enumerate(D['geoms']):
        cl = counts[i * ng:(i + 1) * ng]
        r = dict(R=g['R'], E=g['E'], dE=g['dE'])
        for lab, u in (('raw', None), ('cor', U)):
            e = Q.estimate(cl, D, g, u)
            r[lab] = dict(E=e['E'], G=e['grad'][0], cov=np.array(e['cov']), shots=e['shots'], sigma1=e['sigma1'])
        rows.append(r)
    return rows, err

def gp_error(D, rows, lab='cor'):
    """Relative-energy RMSE (mean removed) and force RMSE of the GP trained on the labels, against the exact curve."""
    t = D['test']; Rt = np.array([x['R'] for x in t]); Et = np.array([x['E'] for x in t]); Gt = np.array([x['dE'] for x in t])
    R = np.array([r['R'] for r in rows]); E = np.array([r[lab]['E'] for r in rows]); G = np.array([r[lab]['G'] for r in rows])
    C = np.array([r[lab]['cov'] for r in rows])
    pe, pg = GP1(True).fit(R, E, G, C).predict(Rt)
    return float(np.std(pe - Et)), float(np.sqrt(np.mean((pg - Gt) ** 2))), pe

def thin(counts, frac, rng, n_label):
    """Keep each shot of the label circuits with probability frac (calibration circuits kept whole)."""
    out = []
    for k, c in enumerate(counts):
        if k >= n_label: out.append(c); continue
        keys = list(c); n = np.array([c[x] for x in keys])
        m = rng.binomial(n, frac)
        while m.sum() < 2:                      # a setting must keep at least two shots
            m = rng.binomial(n, max(frac, 2.0 / n.sum()))
        out.append({x: int(v) for x, v in zip(keys, m) if v > 0})
    return out

def budget_curve(D, counts, fracs=(1/32, 1/16, 1/8, 1/4, 1/2, 1.0), reps=20, seed=1, lab='cor'):
    """GP relative-energy RMSE against the total number of label shots T, by subsampling the measured shots."""
    rng = np.random.default_rng(seed); nl = len(counts) - 2; out = []
    for f in fracs:
        errs = []
        for _ in range(1 if f == 1.0 else reps):
            rows, _ = labels(D, thin(counts, f, rng, nl) if f < 1 else counts)
            try: errs.append(gp_error(D, rows, lab)[0])
            except Exception: pass
        T = f * sum(sum(c.values()) for c in counts[:nl])
        out.append(dict(frac=f, T=T, rmse=float(np.median(errs)), q16=float(np.percentile(errs, 16)), q84=float(np.percentile(errs, 84))))
    return out

def fit_law(curve):
    """Fit eps^2 = A/T + beta^2 (eq 3) to the subsampling curve; also the log-log slope over the smallest budgets."""
    T = np.array([c['T'] for c in curve]); e = np.array([c['rmse'] for c in curve])
    X = np.column_stack([1 / T, np.ones_like(T)]); coef, *_ = np.linalg.lstsq(X, e ** 2, rcond=None)
    A, b2 = coef; slope = np.polyfit(np.log(T), np.log(e), 1)[0]
    return dict(A=float(A), beta=float(math.sqrt(max(b2, 0.0))), slope=float(slope))
