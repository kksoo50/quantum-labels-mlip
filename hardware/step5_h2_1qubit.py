"""Step 5: H2 on ONE qubit (tapered Hamiltonian H = g0 I + g1 Z + g2 X), 20 bond lengths, energy + gradient labels
from the same shots, readout correction, Gaussian-process potential, and the shot-budget test by subsampling.

    python step5_h2_1qubit.py --local   (rehearsal with the ibm_kingston noise model; no QPU time)
    python step5_h2_1qubit.py           (real QPU: one job of about 100 s; asks before submitting)
    python step5_h2_1qubit.py --analyze (analyse the saved counts again; no QPU time)

The 1-qubit Hamiltonian is the exact symmetry block of the 4-qubit H2/STO-3G Hamiltonian that holds the ground state
(ionic and covalent singlet configurations); its lowest energy and Hellmann-Feynman gradient equal the exact (FCI)
values at every bond length. The circuit is one Ry rotation, so there are no two-qubit gates.
"""
import json, os, sys, math, time
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.quantum_info import Statevector
import config as C, qpilot as Q, runtime_util as RU, h2law

SHOTS_PER_GEOMETRY = 5000         # label shots per bond length (Z and X settings together)
CAL_SHOTS = 4000                  # shots for each of the two readout-calibration circuits
RUN_TIME_LIMIT_S = 180            # IBM stops the job after this much run time (run time is longer than the charged time)
ALLOWANCE_S = 600                 # Open Plan: 10 min per 28-day rolling window
MARGIN_S = 15                     # kept unused, because IBM's count can differ slightly from this pilot's log
TAG = 'h2q1' + ('_local' if RU.is_local() else '')   # the rehearsal never blocks or overwrites the real job
ANALYZE_ONLY = '--analyze' in sys.argv
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results' + ('_local' if RU.is_local() else ''))
os.makedirs(OUT, exist_ok=True)
D = Q.load('h2q1')
cfile = os.path.join(RU.WORK, f'{TAG}_counts.json')

def circuit(theta):
    qc = QuantumCircuit(1); qc.ry(theta, 0); return qc

def record_failed_jobs():
    """A job stopped by IBM saves no counts and was not logged; add its charged QPU time to the log."""
    if RU.is_local(): return
    jf = os.path.join(RU.WORK, f'{TAG}_job.json')
    if not os.path.exists(jf) or os.path.exists(cfile): return
    info = json.load(open(jf))
    if any(e.get('job_id') == info['job_id'] for e in RU.log()): return
    sec = None
    try:
        m = RU.connect().job(info['job_id']).metrics().get('usage', {})
        sec = m.get('quantum_seconds') or m.get('qpu_charge_time_seconds') or m.get('seconds')
    except Exception:
        pass
    if sec is None and info['job_id'] == 'dcghnhdq9bcs73a995og': sec = 88.0      # value reported by IBM for this job
    if sec is None: raise SystemExit(f'Could not read the QPU time charged for job {info["job_id"]}; check the Workloads page.')
    info.update(usage_s=float(sec), failed=True); RU.record(info)
    os.rename(jf, jf.replace('.json', f'_{info["job_id"]}_failed.json'))
    print(f'Earlier job {info["job_id"]} (stopped by IBM, no data): {float(sec):.0f} s charged; added to the pilot log.')

if not ANALYZE_ONLY:
    record_failed_jobs()
    # ---------------------------------------------------------------- ideal check (exact probabilities -> same analysis code)
    for g in D['geoms']:
        cl = []
        for ops in D['gops']:
            qc = circuit(g['theta']); Q.add_basis_change(qc, ops)
            cl.append({k: v * 1e9 for k, v in Statevector(qc).probabilities_dict().items() if v > 1e-15})
        r = Q.estimate(cl, D, g)
        assert abs(r['E'] - g['E']) < 1e-8 and abs(r['grad'][0] - g['dE']) < 1e-8
    print('H2 (1 qubit): ideal check passed for all 20 bond lengths (exact energies and gradients recovered).')
    if os.path.exists(cfile) and not RU.is_local():
        raise SystemExit('This job has already been run (work/h2q1_counts.json exists). Use --analyze.')
    plan_f = os.path.join(RU.WORK, 'plan.json')
    bname = json.load(open(plan_f))['backend'] if (os.path.exists(plan_f) and not RU.is_local()) else C.BACKEND
    backend = RU.get_backend(bname)
    # ---------------------------------------------------------------- best single qubit: readout + sx error, current calibration
    t = backend.target; best = None
    for q in range(backend.num_qubits):
        try:
            e = t['measure'][(q,)].error + 10 * t['sx'][(q,)].error
        except Exception:
            continue
        if e is not None and (best is None or e < best[0]): best = (e, q)
    q = best[1]
    print(f'QPU: {backend.name}; physical qubit {q} (readout error {t["measure"][(q,)].error:.4f}, sx error {t["sx"][(q,)].error:.2e})')
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=[q], seed_transpiler=3)
    circs = []; shots = []
    for g in D['geoms']:
        isa = pm.run(circuit(g['theta'])); phys = isa.layout.final_index_layout()[:1]
        circs += [Q.measured_circuit(isa, ops, phys) for ops in D['gops']]
        shots += [int(s) for s in Q.allocate(g['c'], D['groups'], SHOTS_PER_GEOMETRY, 200)]
    circs += Q.calibration_circuits(isa, phys); shots += [CAL_SHOTS, CAL_SHOTS]
    ex = sum(shots)
    real = [e for e in RU.log() if not e.get('local') and e.get('usage_s')]
    rate = max([e['usage_s'] / e['executions'] for e in real if not e.get('failed')] + [0.00028])
    est = 2.0 + rate * ex; used = RU.used_seconds(); left = ALLOWANCE_S - MARGIN_S - used
    print(f'{len(circs)} circuits, {ex:,} shots; estimated QPU time {est:.0f} s (at {1e3*rate:.3f} ms per shot measured on your jobs).')
    print(f'QPU time used by this pilot so far: {used:.0f} s; usable now: {left:.0f} s of the {ALLOWANCE_S} s allowance '
          f'(keeping {MARGIN_S} s unused). Check the Instances page if unsure.')
    if not RU.is_local():
        if est * 1.3 > left:
            raise SystemExit('Not enough time left: lower SHOTS_PER_GEOMETRY at the top of this file.')
        if input(f'Submit the 1-qubit H2 job to {backend.name} now? Type yes: ').strip().lower() != 'yes':
            raise SystemExit('Not submitted.')
    sampler = RU.make_sampler(backend, cap_seconds=RUN_TIME_LIMIT_S)   # IBM also stops any job once the allowance is used up
    sh = shots if not RU.is_local() else shots
    RU.run_and_save(sampler, [(c, None, s) for c, s in zip(circs, sh)], TAG, ex, est, RUN_TIME_LIMIT_S)

# -------------------------------------------------------------------- analysis
counts = json.load(open(cfile))
rows, err = h2law.labels(D, counts)
L = []
def say(s=''): print(s); L.append(s)
say(f'H2 on one qubit (tapered Hamiltonian, no two-qubit gates){" [LOCAL REHEARSAL]" if RU.is_local() else ""}')
say(f'readout errors P(1|0), P(0|1): ({err[0][0]:.4f}, {err[0][1]:.4f})')
say('   R (A)  E_raw-E  E_cor-E  sd(E)  [mEh]   dE_cor-dE  sd(dE) [mEh/A]   z(E_cor)')
zs = []
for r in rows:
    sdE = math.sqrt(r['cor']['cov'][0, 0]); sdG = math.sqrt(r['cor']['cov'][1, 1]); z = (r['cor']['E'] - r['E']) / sdE; zs.append(z)
    say(f'  {r["R"]:.3f} {1e3*(r["raw"]["E"]-r["E"]):8.2f} {1e3*(r["cor"]["E"]-r["E"]):8.2f} {1e3*sdE:6.2f}        '
        f'{1e3*(r["cor"]["G"]-r["dE"]):8.2f}  {1e3*sdG:6.2f}          {z:5.2f}')
zs = np.array(zs)
say(f'z-scores of the corrected energy labels: mean {zs.mean():.2f}, sd {zs.std():.2f} (pure shot noise: 0 and 1)')
res = {}
for lab in ('raw', 'cor'):
    e, f, pe = h2law.gp_error(D, rows, lab); res[lab] = (e, f, pe)
    say(f'GP from {"raw" if lab=="raw" else "readout-corrected"} labels: relative-energy RMSE {1e3*e:.2f} mEh '
        f'(1 kcal/mol = 1.59 mEh); dE/dR RMSE {1e3*f:.2f} mEh/A')
curve = h2law.budget_curve(D, counts, reps=20); law = h2law.fit_law(curve)
say('shot-budget test (subsampling the measured shots): total label shots T -> GP relative-energy RMSE (median, 16-84%)')
for c in curve: say(f'   T = {c["T"]:9.0f}   {1e3*c["rmse"]:6.2f} mEh   [{1e3*c["q16"]:.2f}, {1e3*c["q84"]:.2f}]')
say(f'fit eps^2 = A/T + beta^2 (eq 3): beta = {1e3*law["beta"]:.2f} mEh; log-log slope over all T = {law["slope"]:.2f} (eq 2: -0.5)')
u = {e['tag']: e for e in RU.log()}.get(TAG, {}).get('usage_s')
if u: say(f'QPU usage {u:.1f} s for {sum(sum(c.values()) for c in counts):,} shots')
open(os.path.join(OUT, 'h2_1qubit_report.txt'), 'w').write('\n'.join(L) + '\n')
json.dump(dict(rows=[dict(R=r['R'], E=r['E'], dE=r['dE'], **{k: dict(E=r[k]['E'], G=r[k]['G'], cov=r[k]['cov'].tolist()) for k in ('raw', 'cor')}) for r in rows],
               curve=curve, law=law, usage_s=u, readout_error=err), open(os.path.join(OUT, 'h2_1qubit_summary.json'), 'w'), indent=1)
# figure: potential curve and the shot-budget test
t = D['test']; Rt = np.array([x['R'] for x in t]); Et = np.array([x['E'] for x in t])
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
ax[0].plot(Rt, Et, 'k-', lw=1, label='exact (FCI)'); ax[0].plot(Rt, res['cor'][2], '--', c='#1f4e79', lw=1, label='GP, hardware labels')
ax[0].errorbar([r['R'] for r in rows], [r['cor']['E'] for r in rows], [math.sqrt(r['cor']['cov'][0, 0]) for r in rows], fmt='o', ms=2.5, c='#d55e00', label='hardware labels')
ax[0].set_xlabel('R (Å)'); ax[0].set_ylabel('E (Eh)'); ax[0].legend(frameon=False, fontsize=6)
ax[1].axhspan(-1.594, 1.594, color='#009e73', alpha=0.15, lw=0, label='±1 kcal/mol')
ax[1].plot(Rt, 1e3 * (res['cor'][2] - Et - np.mean(res['cor'][2] - Et)), c='#1f4e79', lw=1, label='GP − exact')
ax[1].errorbar([r['R'] for r in rows], [1e3 * (r['cor']['E'] - r['E']) for r in rows], [1e3 * math.sqrt(r['cor']['cov'][0, 0]) for r in rows], fmt='o', ms=2.5, c='#d55e00', label='label − exact')
ax[1].axhline(0, c='k', lw=0.5); ax[1].set_xlabel('R (Å)'); ax[1].set_ylabel('error (mEh)'); ax[1].legend(frameon=False, fontsize=6)
T = np.array([c['T'] for c in curve]); e = np.array([c['rmse'] for c in curve])
ax[2].errorbar(T, 1e3 * e, [1e3 * (e - [c['q16'] for c in curve]), 1e3 * (np.array([c['q84'] for c in curve]) - e)], fmt='o', ms=3, c='#1f4e79', label='1 qubit (this job)')
ax[2].plot(T, 1e3 * e[-1] * np.sqrt(T[-1] / T), ':', c='0.4', lw=1, label='slope −1/2')
f4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build', 'h2_4q_budget_curve.json')
if os.path.exists(f4):
    c4 = json.load(open(f4)); ax[2].plot([c['T'] for c in c4], [1e3 * c['rmse'] for c in c4], 's-', ms=3, c='#d55e00', lw=0.8, label='4 qubits (step 2 job)')
ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xlabel('label shots T'); ax[2].set_ylabel('GP rel. energy RMSE (mEh)')
ax[2].legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'h2_1qubit.png'), dpi=200); plt.close(fig)
print(f'\nSaved {OUT}/h2_1qubit_report.txt, h2_1qubit_summary.json and h2_1qubit.png')
