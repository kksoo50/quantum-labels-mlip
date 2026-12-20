"""If a step was interrupted after submission: fetch a finished job by its id and save its counts.
    python retrieve_job.py h2            (reads the id from work/h2_job.json)
    python retrieve_job.py water_equilibrium
"""
import json, os, sys
import runtime_util as RU
tag = sys.argv[1]
info = json.load(open(os.path.join(RU.WORK, f'{tag}_job.json')))
job = RU.connect().job(info['job_id'])
print('status:', job.status())
res = job.result()
json.dump([r.data.c.get_counts() for r in res], open(os.path.join(RU.WORK, f'{tag}_counts.json'), 'w'))
info['usage_s'] = RU.job_usage(job)
if not any(e['job_id'] == info['job_id'] and e.get('usage_s') is not None for e in RU.log()):
    RU.record(info)
print('saved; QPU usage', info['usage_s'], 's')
