"""Step 1: choose the QPU, build and transpile every circuit, check them, and estimate the QPU time.
Uses NO QPU time (transpiling runs on your computer). Run it shortly before the jobs, on the same day,
because the transpiler picks the best qubits from the QPU's current calibration.

    python step1_prepare.py                 (real QPU: H2 and water)
    python step1_prepare.py --water-only    (after the H2 job: prepare only the water jobs, on the same QPU as H2)
    python step1_prepare.py --local         (rehearsal with the ibm_kingston noise model on this computer)
"""
import json, os, sys, time
import numpy as np
from qiskit import qpy
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.quantum_info import Statevector
import config as C, qpilot as Q, runtime_util as RU

WATER_ONLY = '--water-only' in sys.argv
t0 = time.time()
old = None
plan_file = os.path.join(RU.WORK, 'plan.json')
if WATER_ONLY and os.path.exists(plan_file):
    old = json.load(open(plan_file))
    if old['local'] != RU.is_local():
        raise SystemExit('The existing plan.json was made in the other mode (real/--local).')
backend = RU.get_backend(old['backend'] if old else C.BACKEND)
print(f'QPU: {backend.name} ({backend.num_qubits} qubits){"  [LOCAL REHEARSAL]" if RU.is_local() else ""}')

def check_ideal(prep, data, geom, ref_E, ref_G):
    """Exact outcome probabilities of the logical circuits -> same analysis code -> must give the exact values."""
    cl = []
    for ops in data['gops']:
        qc = prep.copy(); Q.add_basis_change(qc, ops)
        cl.append({k: v * 1e9 for k, v in Statevector(qc).probabilities_dict().items() if v > 1e-15})
    r = Q.estimate(cl, data, geom)
    dev = max(abs(r['E'] - ref_E), float(np.max(np.abs(np.array(r['grad']) - np.array(ref_G)))))
    assert dev < 1e-8, f'ideal check failed ({dev})'

def build(data, prep_fn, geoms, layout):
    """Transpile each state preparation on the chosen physical qubits, then add the read-out settings."""
    out = []
    pml = generate_preset_pass_manager(optimization_level=3, backend=backend, initial_layout=layout, seed_transpiler=11)
    for g in geoms:
        isa = pml.run(prep_fn(g))
        phys = isa.layout.final_index_layout()[:data['nq']]
        n2 = sum(v for k, v in isa.count_ops().items() if k in ('cz', 'ecr', 'cx', 'rzz'))
        out.append(dict(geom=g, circuits=[Q.measured_circuit(isa, ops, phys) for ops in data['gops']], phys=phys, n2q=n2, depth=isa.depth()))
    return out

plan = dict(backend=backend.name, local=RU.is_local(), created=time.strftime('%Y-%m-%d %H:%M'), jobs=[])
if old:
    plan['jobs'] = [j for j in old['jobs'] if j['tag'] == 'h2']

# ---------------------------------------------------------------- H2
if WATER_ONLY:
    print('H2: skipped (--water-only); the H2 job, its counts and its QPU usage are kept.')
else:
    H2 = Q.load('h2')
    for g in H2['geoms']: check_ideal(Q.h2_state_circuit(g['amp']), H2, g, g['E'], [g['dE']])
    print('H2: ideal check passed for all 20 geometries (exact energies and gradients recovered).')
    line, score = Q.best_line(backend, 4)                  # chain q0 - q2 - q3 - q1 of the H2 circuit
    lay_h2 = [line[0], line[3], line[1], line[2]]
    print(f'H2: physical qubits chosen from the current calibration: {lay_h2} (sum of readout + two-qubit errors {score:.3f})')
    built = build(H2, lambda g: Q.h2_state_circuit(g['amp']), H2['geoms'], lay_h2)
    phys = built[0]['phys']; assert all(b['phys'] == phys for b in built)
    circs = [c for b in built for c in b['circuits']]
    cals = Q.calibration_circuits(built[0]['circuits'][0], phys)
    shots = [int(s) for b in built for s in Q.allocate(b['geom']['c'], H2['groups'], C.H2_SHOTS_PER_GEOMETRY, C.H2_MIN_SHOTS_PER_SETTING)]
    shots += [C.CAL_SHOTS, C.CAL_SHOTS]
    with open(os.path.join(RU.WORK, 'h2_circuits.qpy'), 'wb') as f: qpy.dump(circs + cals, f)
    ex = sum(shots); est = Q.qpu_estimate_seconds(ex)
    plan['jobs'].append(dict(tag='h2', file='h2_circuits.qpy', n_circuits=len(circs) + 2, shots=shots, executions=ex, estimate_s=est,
                             phys=phys, n2q=built[0]['n2q'], depth=built[0]['depth']))
    print(f'H2: {len(circs)} circuits + 2 calibration, qubits {phys}, {built[0]["n2q"]} two-qubit gates, {ex:,} shots, estimated QPU time {est:.0f} s')

# ---------------------------------------------------------------- H2O (geometries of WATER_PLAN, in that order)
W = Q.load('water'); byname = {g['name']: g for g in W['geoms']}
lay_w, score = Q.best_line(backend, 14)                    # Givens rotations act on neighbouring modes: a chain of 14 qubits
print(f'H2O: physical qubits chosen from the current calibration: {lay_w} (sum of errors {score:.3f})')
for name, M in C.WATER_PLAN:
    g = byname[name]
    check_ideal(Q.water_state_circuit(g['givens']), W, g, g['E_state'], g['grad_state'])
    b = build(W, lambda gg: Q.water_state_circuit(gg['givens']), [g], lay_w)[0]
    cals = Q.calibration_circuits(b['circuits'][0], b['phys'])
    tag = f'water_{name}'
    with open(os.path.join(RU.WORK, f'{tag}_circuits.qpy'), 'wb') as f: qpy.dump(b['circuits'] + cals, f)
    sh = [int(s) for s in Q.allocate(g['c'], W['groups'], M, C.WATER_MIN_SHOTS_PER_SETTING)] + [C.CAL_SHOTS, C.CAL_SHOTS]
    ex = sum(sh); est = Q.qpu_estimate_seconds(ex)
    q = g['q']
    plan['jobs'].append(dict(tag=tag, file=f'{tag}_circuits.qpy', n_circuits=len(sh), shots=sh, executions=ex, estimate_s=est,
                             phys=b['phys'], n2q=b['n2q'], depth=b['depth'], geometry=name, max_shots=M))
    print(f'H2O {name} (r1 {q[0]:.3f} A, r2 {q[1]:.3f} A, theta {np.rad2deg(q[2]):.1f} deg): ideal check passed; '
          f'{b["n2q"]} two-qubit gates, depth {b["depth"]}, {ex:,} shots at most, estimated QPU time {est:.0f} s at most')

json.dump(plan, open(plan_file, 'w'), indent=1)
used = RU.used_seconds()
todo = sum(j['estimate_s'] for j in plan['jobs'] if not (j['tag'] == 'h2' and WATER_ONLY))
print(f'\nQPU time already used by this pilot: {used:.0f} s. Estimated QPU time of the jobs still to run, at full size: {todo:.0f} s.')
print(f'Budget for this pilot: {C.BUDGET_SECONDS} s. Step 3 shrinks or skips water jobs so that the total stays within the budget.')
print(f'Preparation took {time.time()-t0:.0f} s on this computer (no QPU time used). Files are in the folder "work".')
