# IBM Quantum pilot: H2 and H2O labels for the shot-budget Letter

This folder runs the measurement scheme of the Letter on a real IBM quantum computer (QPU) within the free
Open Plan (10 minutes of QPU time per 28 days). **All jobs together are kept below 9 minutes (540 s) of QPU time.**

## What is measured

| Job | System and state | Circuits | Shots | Estimated QPU time |
|---|---|---|---|---|
| 1 | **H2**, exact ground state (3 two-qubit gates), 20 bond lengths 0.5–2.0 Å, 9 settings each | 180 + 2 calibration | 191,283 | about 70 s |
| 2 | **H2O equilibrium**, Hartree–Fock (RHF) determinant in the Löwdin basis (72 two-qubit gates), 655 settings | 655 + 2 calibration | up to 337,000 | about 120 s |
| 3 | **H2O stretched** (r1 = 1.30 Å), same | 655 + 2 calibration | up to 337,000 | about 120 s |
| | **Total at full size** | | | **about 310 s (5.2 min); 6.7 min with the 1.3 safety factor** |

* **H2**: the whole potential curve, as in the Letter: energy **and** gradient labels from the same shots, the
  shot covariance of every label, a readout correction, and a Gaussian-process potential trained on the 20 hardware labels.
* **H2O**: a pilot, not a whole surface. The exact (FCI) ground state of water would need thousands of two-qubit gates.
  The RHF determinant needs 72, and its exact energy (E_RHF) and gradient are known, so the hardware bias of
  water energy and gradient labels can be measured directly. (For this state the Hellmann–Feynman labels equal the RHF
  gradient; checked to 10^-6 Eh/Å.) The job also measures the real single-shot spread σ1 and the QPU time per shot,
  which give a hardware-calibrated cost forecast for the full water surface (eq 3 of the Letter).
* **H2O bond-breaking scan** (this run). One O–H bond is stretched, r1 = 0.85, 0.99, 1.20, 1.50, 2.00, 2.50 Å, with
  r2 = 0.989 Å and θ = 100.0° fixed. The prepared state is the **UHF** determinant (40 Givens rotations, 80 two-qubit
  gates), which dissociates correctly in shape (RHF does not): the exact UHF curve rises 134 mEh from the minimum to 2.5 Å.
  At 0.85–1.20 Å UHF equals RHF; spin symmetry breaks between 1.2 and 1.5 Å. For a UHF determinant the Hellmann–Feynman
  gradient equals the UHF gradient (checked to 1e-7 Eh/Å). 200 000 shots per geometry give about 45 mEh shot noise on
  each energy label and 7–56 mEh/Å on dE/dr1; a gradient-enhanced GP through the 6 labels is expected to reproduce
  the curve to about 18 mEh RMS from shot noise alone. Any larger error is hardware bias (β in eq 3).

## How QPU time is counted (and why transpiling is free)

* IBM bills the time the QPU is locked for your job: about 2 s per job plus about 0.35 ms per shot (IBM's estimate).
* **Transpiling ("compiling") runs on your computer and costs no QPU time.** It is done in step 1, before any job.
* **Waiting in the queue costs no QPU time** (it can take minutes to hours).
* Safety features: every estimate is multiplied by 1.3; each job has a hard time cap equal to what is left of the
  540 s; the water jobs are sized from the QPU time **actually used** by the H2 job; nothing is submitted without
  you typing `yes`.

## One-time setup (Windows, PowerShell)

1. Install Python 3.12 from python.org (tick "Add python.exe to PATH").
2. Open PowerShell in this folder and run:
   ```
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   (If PowerShell refuses to run Activate.ps1: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again.)
3. Save your account **once** (the key is typed into a hidden prompt; it is never written into these scripts):
   ```
   python step0_save_account.py
   ```
   Paste the API key and the instance CRN from your private note when asked. The script lists the QPUs you can use.

## Optional rehearsal (no QPU time; H2 about 5 min, each water geometry 20–40 min on a laptop)

Runs exactly the same code against the noise model of ibm_kingston on your own computer, with 5% of the shots:
```
python step1_prepare.py --local
python step2_run_h2.py --local
python step3_run_water.py --local
python step4_analyze.py --local
```
Results go to `results_local/`; `example_rehearsal/` shows what they look like. To rehearse only one water geometry, set
`WATER_PLAN = [("r1_0.99", 200000)]` in config.py for the rehearsal. **Delete the `work` folder before the real run**
(it holds the rehearsal circuits and log).

## Real run (same day, in this order)

```
python step1_prepare.py        # about 1-2 min on your computer; no QPU time
python step2_run_h2.py         # type yes; QPU about 70 s
python step3_run_water.py      # type yes for each water job; QPU about 120 s each, fewer shots if less time is left
python step4_analyze.py        # no QPU time; writes results/report.txt, summary.json, h2_hardware.png
```
Run step 1 shortly before step 2: it picks the physical qubits with the lowest readout and gate errors from the
QPU's **current** calibration. If a window closes after a job was submitted, the job still runs; fetch it with
`python retrieve_job.py h2` (or `water_r1_0.99`, `water_r1_1.50`, …, `water_r1_0.85`).

**Water after an H2 job that is already done** (your case): keep the `work` folder (it holds the H2 counts and the
QPU-time log) and run
```
python step1_prepare.py --water-only   # 3-5 min on your computer; no QPU time; H2 is not touched
python step3_run_water.py              # type yes for each job; skips any geometry already measured
python step4_analyze.py                # H2 + water labels + the water bond-breaking curve
```
Step 3 sizes each job from the QPU time left (540 s budget, 1.3 safety factor) and skips a job that would not fit.

Check your remaining time at any point on the IBM Quantum Platform dashboard (Instances / Workloads pages).

## Settings (config.py)

* `BUDGET_SECONDS = 540` – total QPU time for all jobs of the pilot.
* `H2_SHOTS_PER_GEOMETRY = 8000` – shots per H2 geometry.
* `WATER_PLAN` – water geometries in the order they are run, each with its largest number of shots (reduced
  automatically when less time is left). Six points of 200 000 shots use about 6 × 65 s at the QPU time per shot
  measured on ibm_fez.
* `BACKEND = None` – least busy QPU; or set e.g. `"ibm_kingston"`.

## What to look for in results/report.txt

* **H2**: label errors (hardware − exact) before and after readout correction; the relative-energy and force RMSE of the
  Gaussian-process potential trained on the 20 hardware labels (1 kcal/mol = 1.59 mEh); the mean and spread of the
  label bias. Shot noise alone would give about 0.5 mEh with these shots; any excess is hardware bias (β in eq 3).
* **H2O**: energy and gradient of the RHF state on hardware against the exact values, with error bars and z-scores;
  the single-shot spread σ1; QPU time per shot. With these, eq 3 predicts the shot budget of a hardware water surface.
* **H2O scan**: the energy-label errors at the six geometries, and the relative-energy RMSE of the GP curve trained on
  the hardware labels against the exact UHF curve (raw and readout-corrected); figure water_scan_hardware.png.

## Files

* `inputs/` – Pauli strings, coefficients c_P and dc_P/dq, settings and exact reference values (made with PySCF and
  OpenFermion; not needed on your computer).
* `qpilot.py` – circuits, readout correction, estimators; `runtime_util.py` – connection and job handling;
  `gp1d.py` – the Gaussian-process potential; `config.py` – settings.
* `work/` – transpiled circuits, job ids, raw counts and the QPU-usage log (created by the scripts).
