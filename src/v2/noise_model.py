"""Realistic noise and mitigation for the water labels (SI Section S16).
State-preparation noise: sparse Pauli-Lindblad channel on a line of 14 qubits (one-qubit X, Y, Z generators on every
qubit and two-qubit generators P_j Q_{j+1} on neighbours), heterogeneous rates, scaled to a whole-circuit error
probability p = 1 - prod_k (1 - q_k), q_k = (1 - exp(-2 lambda_k))/2. Readout: twirled (symmetric) bit flips r_j.
A Pauli channel multiplies <P> by its fidelity f_P = exp(-2 sum_k lambda_k [Q_k anticommutes with P])."""
import numpy as np
from scipy.optimize import brentq
n = 14
LET = {'X': (1, 0), 'Y': (1, 1), 'Z': (0, 1)}
def generators():
    gens = []
    for j in range(n):
        for L, (x, z) in LET.items(): gens.append(((x << j), (z << j), 1))
    for j in range(n - 1):
        for A, (xa, za) in LET.items():
            for B, (xb, zb) in LET.items(): gens.append((((xa << j) | (xb << (j + 1))), ((za << j) | (zb << (j + 1))), 2))
    return gens
GENS = generators()
_rng = np.random.default_rng(20261209)
_w = np.exp(0.5 * _rng.standard_normal(len(GENS)))
_one = np.array([g[2] == 1 for g in GENS])
_w[_one] *= 0.30 / _w[_one].sum(); _w[~_one] *= 0.70 / _w[~_one].sum()      # two-qubit terms carry 70% of the rate
RATE_SHAPE = _w                                                            # relative rates, sum 1
READOUT = _rng.uniform(0.005, 0.02, n)                                     # symmetric readout flip probability per qubit
LEARN_ERR = 1 + 0.10 * _rng.standard_normal(len(GENS))                     # PEC model rates: 10% relative error
def rates(p):
    """absolute generator rates lambda_k giving whole-circuit error probability p"""
    def perr(s):
        q = (1 - np.exp(-2 * s * RATE_SHAPE)) / 2
        return 1 - np.prod(1 - q) - p
    s = brentq(perr, 1e-12, 50.0); return s * RATE_SHAPE
def anticomm_matrix(xs, zs):
    """A[k, P] = 1 if generator k anticommutes with string P"""
    def pc(a): return np.bitwise_count(np.asarray(a, dtype=np.uint64)).astype(np.int64)
    A = np.zeros((len(GENS), len(xs)), np.int8)
    for k, (gx, gz, _) in enumerate(GENS):
        A[k] = pc((np.asarray(xs, np.uint64) & np.uint64(gz)) ^ (np.asarray(zs, np.uint64) & np.uint64(gx))) & 1
    return A
def readout_fid(xs, zs):
    sup = np.asarray(xs, np.int64) | np.asarray(zs, np.int64)
    f = np.ones(len(xs))
    for j in range(n): f *= np.where((sup >> j) & 1, 1 - 2 * READOUT[j], 1.0)
    return f
def schemes(p, A, f_ro):
    """factor multiplying each exact <P> (identity included as index 0) and the variance overhead gamma^2, per scheme"""
    lam = rates(p); L = 2 * (lam @ A)                 # 2*sum_k lambda_k a_kP
    fs = np.exp(-L)
    lam_m = lam * np.clip(LEARN_ERR, 0.5, None); fm = np.exp(-2 * (lam_m @ A))
    a = np.array([3., -3., 1.])                       # Richardson for noise scales 1, 2, 3
    zne = sum(ac * np.exp(-(c + 1) * L) for c, ac in enumerate(a))
    out = {
        'global depolarization': (np.where(np.arange(len(fs)) == 0, 1.0, 1 - p), 1.0, False),
        'no mitigation': (fs * f_ro, 1.0, False),
        'readout correction': (fs, 1.0, True),
        'PEC + readout': (fs / fm, float(np.exp(2 * lam_m.sum())) ** 2, True),
        'ZNE + readout': (zne, 3 * float((a ** 2).sum()), True),
    }
    for k in out: out[k][0][0] = 1.0                   # identity term is exact
    return out, lam
