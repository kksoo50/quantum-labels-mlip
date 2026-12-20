"""Harmonic frequencies of water from gradients in internal coordinates (r1, r2, theta), Wilson GF method."""
import numpy as np
M_H, M_O = 1.00782503, 15.99491462          # amu
FAC = 4.3597447222e-18 / (1.66053906660e-27 * 1e-20)   # Eh/(amu A^2) -> s^-2
C_CM = 2.99792458e10
def gmatrix(r, th):
    mH, mO = 1 / M_H, 1 / M_O
    G = np.zeros((3, 3))
    G[0, 0] = G[1, 1] = mH + mO
    G[0, 1] = G[1, 0] = mO * np.cos(th)
    G[0, 2] = G[2, 0] = G[1, 2] = G[2, 1] = -mO * np.sin(th) / r
    G[2, 2] = 2 * (mH + mO - mO * np.cos(th)) / r ** 2
    return G
def hessian_from_gradients(g_r1m, g_r1p, g_tm, g_tp, h, d):
    """Central differences: column r1 from r1 -/+ h, column theta from theta -/+ d; column r2 by the r1<->r2 symmetry."""
    c1 = (np.array(g_r1p) - np.array(g_r1m)) / (2 * h)
    c3 = (np.array(g_tp) - np.array(g_tm)) / (2 * d)
    F = np.zeros((3, 3)); F[:, 0] = c1; F[:, 2] = c3
    F[:, 1] = [c1[1], c1[0], c1[2]]
    return 0.5 * (F + F.T)
def frequencies(F, r, th):
    """Returns (symmetric stretch, bend, asymmetric stretch) in cm^-1 and the force constants k_s, k_a (Eh/A^2)."""
    G = gmatrix(r, th)
    U = np.array([[1, 1, 0], [0, 0, np.sqrt(2)], [1, -1, 0]]) / np.sqrt(2)   # rows: S (sym), theta, A (asym)
    Fs = U @ F @ U.T; Gs = U @ G @ U.T
    a1 = np.linalg.eigvals(Gs[:2, :2] @ Fs[:2, :2]).real
    b2 = Gs[2, 2] * Fs[2, 2]
    nu = lambda lam: np.sign(lam) * np.sqrt(abs(lam) * FAC) / (2 * np.pi * C_CM)
    a1 = sorted(nu(x) for x in a1)
    return dict(sym_stretch=a1[1], bend=a1[0], asym_stretch=nu(b2), k_sym=F[0, 0] + F[0, 1], k_asym=F[0, 0] - F[0, 1], k_bend=F[2, 2])

def stretch_only(g_r1m, g_r1p, h, r, th):
    """Symmetric and asymmetric stretch from the r1 column alone (the bend coupling changes the symmetric stretch by ~0.2%)."""
    c1 = (np.array(g_r1p) - np.array(g_r1m)) / (2 * h); k11, k12 = c1[0], c1[1]
    G = gmatrix(r, th); Gss = G[0, 0] + G[0, 1]; Gaa = G[0, 0] - G[0, 1]
    nu = lambda lam: np.sign(lam) * np.sqrt(abs(lam) * FAC) / (2 * np.pi * C_CM)
    return dict(sym_stretch=nu(Gss * (k11 + k12)), asym_stretch=nu(Gaa * (k11 - k12)), k_sym=k11 + k12, k_asym=k11 - k12)
