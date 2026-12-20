"""Connection, job submission and bookkeeping for the IBM pilot."""
import json, os, sys, time, datetime
import config as C

WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work')
os.makedirs(WORK, exist_ok=True)
LOG = os.path.join(WORK, 'usage_log.json')

def is_local():
    return '--local' in sys.argv

def connect():
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService(name=C.ACCOUNT_NAME)

def get_backend(name=None):
    """Real QPU, or (with --local) the ibm_kingston noise model run on this computer."""
    if is_local():
        from qiskit_ibm_runtime.fake_provider import FakeKingston
        return FakeKingston()
    service = connect()
    if name:
        return service.backend(name)
    return service.least_busy(operational=True, simulator=False, min_num_qubits=14)

def make_sampler(backend, cap_seconds=None):
    from qiskit_ibm_runtime import SamplerV2 as Sampler
    s = Sampler(mode=backend)
    if not is_local():
        if C.DYNAMICAL_DECOUPLING:
            s.options.dynamical_decoupling.enable = True
            s.options.dynamical_decoupling.sequence_type = 'XpXm'
        if cap_seconds is not None:
            s.options.max_execution_time = max(10, int(cap_seconds))
    return s

def log():
    return json.load(open(LOG)) if os.path.exists(LOG) else []

def used_seconds():
    """QPU seconds already used by the jobs of this pilot (real runs only)."""
    return sum(e.get('usage_s') or 0 for e in log() if not e.get('local'))

def record(entry):
    L = log(); L.append(entry); json.dump(L, open(LOG, 'w'), indent=1)

def job_usage(job):
    for f in (lambda: job.usage(), lambda: job.metrics()['usage']['quantum_seconds']):
        try:
            u = f()
            if u is not None: return float(u)
        except Exception:
            pass
    return None

def run_and_save(sampler, pubs, tag, executions, estimate_s, cap_s):
    """Submit one job, save its id at once, wait, save all counts and the usage."""
    t0 = time.time()
    job = sampler.run(pubs)
    jid = job.job_id()
    info = dict(tag=tag, job_id=jid, submitted=datetime.datetime.now().isoformat(timespec='seconds'),
                executions=int(executions), estimate_s=round(estimate_s, 1), cap_s=cap_s, local=is_local())
    json.dump(info, open(os.path.join(WORK, f'{tag}_job.json'), 'w'), indent=1)
    print(f'  job {jid} submitted; waiting (queue time does not count against your QPU minutes) ...', flush=True)
    res = job.result()
    counts = [r.data.c.get_counts() for r in res]
    json.dump(counts, open(os.path.join(WORK, f'{tag}_counts.json'), 'w'))
    info['usage_s'] = 0.0 if is_local() else job_usage(job)
    info['wall_s'] = round(time.time() - t0, 1)
    record(info)
    print(f'  done: {len(counts)} circuits saved to work/{tag}_counts.json; QPU usage {info["usage_s"]} s')
    return counts, info
