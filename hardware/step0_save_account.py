"""Step 0 (once): store your IBM Quantum API key and instance CRN on THIS computer.

The key is typed into a hidden prompt and saved by Qiskit in your user folder (.qiskit/qiskit-ibm.json).
It is never written into any of these scripts and never printed.
Paste with a RIGHT-CLICK in the PowerShell window (Ctrl+V may insert an invisible character instead).
"""
from getpass import getpass
from qiskit_ibm_runtime import QiskitRuntimeService
import config as C

def clean(s):
    s2 = ''.join(ch for ch in s if ord(ch) >= 32).strip().strip('"\'').strip()
    return s2, s2 != s

for attempt in range(3):
    raw = getpass('Paste your IBM Quantum API key with a right-click (input hidden), then press Enter: ')
    token, changed = clean(raw)
    print(f'  received {len(token)} characters' + ('  (removed spaces, quotes or invisible characters)' if changed else ''))
    if len(token) < 30:
        print('  That is too short for an API key (usually 44 characters). Copy the key again and retry.')
        continue
    crn, _ = clean(input('Paste the CRN of your Open Plan instance (starts with "crn:"), then press Enter: '))
    if not crn.startswith('crn:'):
        print('  The CRN must start with "crn:". Copy it again from the Instances page and retry.')
        continue
    print('  testing the key with IBM (nothing saved yet) ...')
    try:
        service = QiskitRuntimeService(channel='ibm_quantum_platform', token=token, instance=crn)
        backends = service.backends(simulator=False)
    except Exception as e:
        msg = str(e)
        print('  IBM did not accept this key/CRN pair:', msg[:200])
        if 'token' in msg.lower():
            print('  -> The API key is not valid for this account. Make sure you copied the whole key; if it still fails,')
            print('     create a new API key on quantum.cloud.ibm.com (same IBM account as the instance) and retry.')
        else:
            print('  -> Check that the CRN belongs to the same account as the key.')
        continue
    QiskitRuntimeService.save_account(channel='ibm_quantum_platform', token=token, instance=crn,
                                      name=C.ACCOUNT_NAME, set_as_default=True, overwrite=True)
    print('Saved. QPUs visible to this instance:')
    for b in backends:
        try:
            st = b.status(); print(f'  {b.name:16s} {b.num_qubits:4d} qubits  operational={st.operational}  pending jobs={st.pending_jobs}')
        except Exception:
            print('  ', b.name)
    break
else:
    print('\nNot saved after 3 attempts. See the messages above.')
