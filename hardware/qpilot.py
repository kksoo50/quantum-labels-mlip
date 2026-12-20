"""
qpilot.py - shared code for the IBM Quantum pilot of the shot-budget Letter (H2 and H2O, STO-3G).

Conventions
- Qubit j of a Pauli string is circuit (virtual) qubit j; it is measured into classical bit j.
- In a Sampler bitstring, classical bit j is character  bits[-1 - j]  (Qiskit: bit 0 is rightmost).
- Pauli strings, coefficients c_P, derivatives dc_P/dq and the qubit-wise (QWC) settings come from
  inputs/*.json, built with PySCF + OpenFermion exactly as in the Letter (Lowdin basis, Jordan-Wigner).
"""
import json, math, numpy as np
from qiskit import QuantumCircuit, ClassicalRegister
from qiskit.circuit.library import XXPlusYYGate, StatePreparation

import os
HERE = os.path.dirname(os.path.abspath(__file__))
def load(name):
    return json.load(open(os.path.join(HERE, 'inputs', f'{name}_inputs.json')))

# ----------------------------------------------------------------------------- state preparation
def h2_state_circuit(amp):
    """Exact H2 ground state. Up electron on A or B -> logical bit x on qubit 2 (qubit 0 = NOT x);
    down electron -> logical bit y on qubit 3 (qubit 1 = NOT y). amp = (psi_00, psi_01, psi_10, psi_11) over (x, y)."""
    qc = QuantumCircuit(4)
    a00, a01, a10, a11 = amp
    v = np.zeros(4); v[0b00] = a00; v[0b10] = a01; v[0b01] = a10; v[0b11] = a11   # qiskit index = x*1 + y*2 on (q2, q3)
    v = v / np.linalg.norm(v)
    qc.append(StatePreparation(v), [2, 3])
    qc.x(0); qc.x(1)
    qc.cx(2, 0); qc.cx(3, 1)
    return qc

def water_state_circuit(givens):
    """RHF determinant of water in the Lowdin basis: modes 0-9 occupied, then 36 nearest-neighbour Givens rotations."""
    qc = QuantumCircuit(14)
    for k in range(10): qc.x(k)
    for (i, j, th) in givens:
        qc.append(XXPlusYYGate(2 * th, np.pi / 2), [i, j])
    return qc

# ----------------------------------------------------------------------------- settings
def add_basis_change(qc, ops, phys=None):
    """Rotate each qubit so that a Z read-out measures the requested Pauli (X: H; Y: S^dagger then H),
    written with native gates rz and sx (H = rz(pi/2) sx rz(pi/2) up to a global phase)."""
    for j, op in enumerate(ops):
        q = j if phys is None else phys[j]
        if op == 'X':
            qc.rz(np.pi / 2, q); qc.sx(q); qc.rz(np.pi / 2, q)
        elif op == 'Y':
            qc.rz(-np.pi / 2, q); qc.rz(np.pi / 2, q); qc.sx(q); qc.rz(np.pi / 2, q)
    return qc

def measured_circuit(prep_isa, ops, phys):
    """prep_isa: transpiled state-preparation circuit; phys[j]: physical qubit holding virtual qubit j at the end."""
    qc = prep_isa.copy()
    creg = ClassicalRegister(len(ops), 'c'); qc.add_register(creg)
    add_basis_change(qc, ops, phys)
    for j in range(len(ops)): qc.measure(phys[j], creg[j])
    return qc

def calibration_circuits(template_isa, phys):
    """All-0 and all-1 preparations on the same physical qubits, for per-qubit readout errors."""
    out = []
    for flip in (False, True):
        qc = QuantumCircuit(template_isa.num_qubits)
        creg = ClassicalRegister(len(phys), 'c'); qc.add_register(creg)
        for j, q in enumerate(phys):
            if flip: qc.x(q)
            qc.measure(q, creg[j])
        out.append(qc)
    return out

# ----------------------------------------------------------------------------- shot allocation (rule of the Letter, with a floor)
def allocate(c, groups, M, nmin):
    w = np.array([np.abs(np.array(c)[g]).sum() for g in groups]); f = w / w.sum()
    return np.maximum(nmin, np.round(M * f)).astype(int)

# ----------------------------------------------------------------------------- analysis
def zmask_qubits(pauli):
    return [j for j, _ in pauli]

def readout_weights(cal_counts, nq):
    """Per-qubit weights u_q(b) such that <prod Z_q>_true = sum_b p_meas(b) prod_q u_q(b_q) (tensored inversion)."""
    c0, c1 = cal_counts
    n0 = sum(c0.values()); n1 = sum(c1.values())
    U = np.zeros((nq, 2)); err = []
    for q in range(nq):
        e0 = sum(v for k, v in c0.items() if k[-1 - q] == '1') / n0      # P(read 1 | prepared 0)
        e1 = sum(v for k, v in c1.items() if k[-1 - q] == '0') / n1      # P(read 0 | prepared 1)
        A = np.array([[1 - e0, e1], [e0, 1 - e1]])                       # rows: measured 0/1, columns: true 0/1
        U[q] = np.linalg.inv(A).T @ np.array([1.0, -1.0])
        err.append((e0, e1))
    return U, err

def setting_stats(counts, paulis, idx, coef, U=None):
    """Mean and covariance of the per-shot samples O(b) = sum_P coef_P * value_P(b) in one setting.
    coef: (n_rows, n_paulis) array (row 0 energy, rows 1.. gradient). U: readout weights or None (raw)."""
    keys = list(counts.keys()); n = np.array([counts[k] for k in keys], float); N = n.sum()
    bits = np.array([[int(k[-1 - q]) for q in range(len(keys[0]))] for k in keys])
    vals = np.ones((len(idx), len(keys)))
    for r, p in enumerate(idx):
        for q in zmask_qubits(paulis[p]):
            vals[r] *= (1 - 2 * bits[:, q]) if U is None else U[q][bits[:, q]]
    O = coef[:, idx] @ vals                                             # n_rows x n_outcomes
    mu = O @ n / N
    S = (O * n) @ O.T / N - np.outer(mu, mu)
    cov = S / (N - 1) if N > 1 else np.zeros_like(S)
    return mu, cov, int(N), S

def estimate(counts_list, data, geom, U=None):
    """Energy and gradient estimate, their covariance, and the empirical single-shot spread."""
    c = np.array(geom['c']); dc = np.atleast_2d(np.array(geom['dc']))
    coef = np.vstack([c, dc]); paulis = data['paulis']
    est = coef[:, 0].copy()                      # identity: known exactly, no shots
    cov = np.zeros((coef.shape[0],) * 2); Ntot = 0; s1sq = 0.0; per = []
    for g, counts in zip(data['groups'], counts_list):
        mu, cv, N, S = setting_stats(counts, paulis, g, coef, U)
        est += mu; cov += cv; Ntot += N; per.append((N, S[0, 0]))
    f = np.array([N for N, _ in per]) / Ntot
    sigma1 = math.sqrt(sum(s / fi for (N, s), fi in zip(per, f)))   # single-shot spread for the allocation used
    return dict(E=float(est[0]), grad=est[1:].tolist(), cov=cov.tolist(), shots=Ntot, sigma1=sigma1)

def qpu_estimate_seconds(executions, subjobs=1):
    """IBM quick formula for usage without advanced mitigation: about 2 s per sub-job + 0.35 ms per execution."""
    return 2.0 * subjobs + 0.00035 * executions

# ----------------------------------------------------------------------------- choosing good physical qubits
def best_line(backend, L, beam=3000):
    """Chain of L connected physical qubits with the smallest sum of readout errors and two-qubit gate errors,
    taken from the QPU's current calibration (backend.target). Returns the list of physical qubits in chain order."""
    t = backend.target
    def ro(q):
        try:
            e = t['measure'][(q,)].error
            return 1.0 if e is None else float(e)
        except Exception:
            return 1.0
    twoq = [g for g in ('cz', 'ecr', 'cx') if g in t.operation_names]
    edge = {}
    for g in twoq:
        for qargs, props in t[g].items():
            if qargs is None or len(qargs) != 2: continue
            e = props.error if props is not None and props.error is not None else 1.0
            a, b = qargs; k = (min(a, b), max(a, b)); edge[k] = min(edge.get(k, 1.0), float(e))
    nbr = {}
    for (a, b), e in edge.items():
        if e < 0.5: nbr.setdefault(a, []).append(b); nbr.setdefault(b, []).append(a)
    R = {q: ro(q) for q in nbr}
    paths = [((R[q]), [q]) for q in nbr if R[q] < 0.2]
    for _ in range(L - 1):
        new = []
        for s, p in paths:
            for n in nbr[p[-1]]:
                if n in p or R[n] >= 0.2: continue
                new.append((s + R[n] + edge[(min(p[-1], n), max(p[-1], n))], p + [n]))
        new.sort(key=lambda x: x[0]); paths = new[:beam]
    if not paths: raise RuntimeError('no suitable chain of qubits found')
    return paths[0][1], paths[0][0]
