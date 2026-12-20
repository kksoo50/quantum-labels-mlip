"""Step 3: run the H2O jobs, one job per geometry, each sized to the QPU time that is really left.

The cost per shot is taken from the H2 job that has just run (its measured QPU usage), so the estimate
includes the real overheads of your QPU. A water job is submitted only if it fits, with the safety factor,
into what is left of BUDGET_SECONDS; otherwise its shots are reduced, or the job is skipped.

    python step3_run_water.py            (real QPU; asks for confirmation before each job)
    python step3_run_water.py --local    (rehearsal on this computer)
"""
import json, os
import numpy as np
from qiskit import qpy
import config as C, qpilot as Q, runtime_util as RU

plan = json.load(open(os.path.join(RU.WORK, 'plan.json')))
if plan['local'] != RU.is_local():
    raise SystemExit('plan.json was made for a different mode; run step1_prepare.py again with the same flag.')
W = Q.load('water')
h2log = [e for e in RU.log() if e['tag'] == 'h2' and e.get('local') == RU.is_local()]
rate = 0.00035; over = 2.0                                  # IBM quick formula: 2 s per sub-job + 0.35 ms per shot
if h2log and h2log[-1].get('usage_s'):
    rate = max(rate, (h2log[-1]['usage_s'] - over) / h2log[-1]['executions'])
    print(f'Measured cost from the H2 job: {rate*1e3:.3f} ms per shot (plus about {over:.0f} s per job).')
backend = None
for name, Mcap in C.WATER_PLAN:
    js = [j for j in plan['jobs'] if j.get('geometry') == name]
    if not js:
        print(f'H2O {name}: not in plan.json; run  python step1_prepare.py --water-only  first.'); continue
    job = js[0]
    if os.path.exists(os.path.join(RU.WORK, f'{job["tag"]}_counts.json')):
        print(f'H2O {name}: already measured; skipped.'); continue
    g = [x for x in W['geoms'] if x['name'] == name][0]
    left = C.BUDGET_SECONDS - RU.used_seconds()
    # the largest number of shots that fits: (over + rate*(M + calibration)) * SAFETY <= left, with subjob overhead for ~1300 circuits
    over_w = over * 3
    M = int(min(Mcap, (left / C.SAFETY - over_w) / rate - 2 * C.CAL_SHOTS))
    if M < C.WATER_MIN_SHOTS_PER_GEOMETRY:
        print(f'H2O {name}: only {left:.0f} s left, not enough for a useful job; skipped.'); continue
    shots = [int(s) for s in Q.allocate(g['c'], W['groups'], M, C.WATER_MIN_SHOTS_PER_SETTING)] + [C.CAL_SHOTS, C.CAL_SHOTS]
    ex = sum(shots); est = over_w + rate * ex
    if est * C.SAFETY > left:
        print(f'H2O {name}: estimate {est:.0f} s does not fit into {left:.0f} s; skipped.'); continue
    print(f'H2O {name}: {len(shots)} circuits, {ex:,} shots, estimated QPU time {est:.0f} s; pilot budget left {left:.0f} s.')
    if not RU.is_local():
        if input(f'Submit the H2O {name} job to {plan["backend"]} now? Type yes: ').strip().lower() != 'yes':
            print('  not submitted.'); continue
    if backend is None: backend = RU.get_backend(plan['backend'])
    circs = qpy.load(open(os.path.join(RU.WORK, job['file']), 'rb'))
    sampler = RU.make_sampler(backend, cap_seconds=left)
    if RU.is_local(): shots = [max(20, int(s * C.LOCAL_SHOT_SCALE)) for s in shots]; ex = sum(shots)
    pubs = [(c, None, s) for c, s in zip(circs, shots)]
    RU.run_and_save(sampler, pubs, job['tag'], ex, est, left)
    print(f'  pilot QPU time used so far: {RU.used_seconds():.0f} s of {C.BUDGET_SECONDS} s')
print('Next: python step4_analyze.py' + (' --local' if RU.is_local() else ''))
