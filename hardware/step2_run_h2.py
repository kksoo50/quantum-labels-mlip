"""Step 2: run the H2 job (20 bond lengths x 9 settings + 2 readout-calibration circuits) as ONE job.

    python step2_run_h2.py            (real QPU; asks for confirmation before submitting)
    python step2_run_h2.py --local    (rehearsal on this computer)
"""
import json, os
from qiskit import qpy
import config as C, qpilot as Q, runtime_util as RU

plan = json.load(open(os.path.join(RU.WORK, 'plan.json')))
if plan['local'] != RU.is_local():
    raise SystemExit('plan.json was made for a different mode; run step1_prepare.py again with the same flag.')
job = [j for j in plan['jobs'] if j['tag'] == 'h2'][0]
circs = qpy.load(open(os.path.join(RU.WORK, job['file']), 'rb'))
used = RU.used_seconds(); left = C.BUDGET_SECONDS - used
need = job['estimate_s'] * C.SAFETY
print(f'H2 job: {len(circs)} circuits, {job["executions"]:,} shots, estimated QPU time {job["estimate_s"]:.0f} s '
      f'(x{C.SAFETY} = {need:.0f} s). Pilot budget left: {left:.0f} s.')
if need > left:
    raise SystemExit('Not enough budget left for the H2 job; reduce H2_SHOTS_PER_GEOMETRY in config.py and rerun step 1.')
if not RU.is_local():
    if input('Submit the H2 job to %s now? Type yes: ' % plan['backend']).strip().lower() != 'yes':
        raise SystemExit('Not submitted.')
backend = RU.get_backend(plan['backend'])
cap = left                       # the job is stopped by IBM only if it would exceed the whole remaining pilot budget
sampler = RU.make_sampler(backend, cap_seconds=cap)
sh = job['shots'] if not RU.is_local() else [max(20, int(s * C.LOCAL_SHOT_SCALE)) for s in job['shots']]
pubs = [(c, None, s) for c, s in zip(circs, sh)]
RU.run_and_save(sampler, pubs, 'h2', sum(sh), job['estimate_s'], cap)
print(f'Pilot QPU time used so far: {RU.used_seconds():.0f} s of {C.BUDGET_SECONDS} s. Next: python step3_run_water.py')
