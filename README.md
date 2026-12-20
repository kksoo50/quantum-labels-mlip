# quantum-labels-mlip

Code and data for the Letter

> K. S. Kim, **"Chemically Accurate Potential-Energy Surfaces from Fewer Quantum Shots than a Single Accurate Energy"**, submitted to *The Journal of Physical Chemistry Letters* (2026).

A quantum computer is used as the *label source* of a classical machine-learned potential. Finite-shot measurements of exact ground states of water (STO-3G, 14 qubits, Jordan–Wigner mapping, Löwdin-orthonormalized atomic-orbital basis) are emulated across O–H bond breaking. The repository contains the scripts and every data set and result used in the Letter and its Supporting Information.

Main findings reproduced here: (i) the energy and all internal-coordinate gradients come from the same measurement record; (ii) the error of a gradient-enhanced Gaussian-process potential depends almost only on the total number of shots, ε ≈ σ₁(κ/T)^½ with κ = 0.33; (iii) systematic bias (CCSD(T), MP2, global depolarization) does not average out; (iv) the law carries over to ammonia (STO-3G, 16 qubits, six coordinates; κ = 0.32), and fully commuting measurement sets lower the total cost for water 17–19-fold (Supporting Information Sections S11 and S12).

## Contents
| Path | Content |
|---|---|
| `src/engine.py` | Löwdin-basis integrals (PySCF), integral-to-Pauli map (OpenFermion Jordan–Wigner), ground states in the 441-dimensional N = 10, S_z = 0 sector, Pauli-coefficient derivatives, qubit-wise commuting grouping, shot allocation, emulated multinomial measurement with the 4 × 4 energy–gradient covariance |
| `src/gen.py` | Finite-shot labels for the training pool and exact test labels |
| `src/classical.py` | RHF, MP2, CCSD and CCSD(T) energies and analytic gradients (PySCF) |
| `src/gp.py` | Gradient-enhanced, bond-exchange-symmetric Gaussian-process potential with known shot covariance |
| `src/common.py` | Data loading and shared helpers |
| `src/exp_noise.py`, `exp_grid.py`, `fit_law.py`, `exp_bias.py`, `exp_valid.py` | Label statistics, N × M learning grids, cost-law fits, noise versus bias, frequencies and dissociation curves |
| `src/figures.py`, `make_figs.py`, `make_fig1.py`, `make_figS8.py`, `fig_concept.py` | Figures 1–4 and Figure S8 (`figs/TOC_graphic.png` is an illustration prepared with generative AI tools, not produced by code) (Figure 1, the H₂ case, reads the hardware counts and the H₂ grids; run `hardware/make_figS7.py` first) |
| `src/kappa_weights.py` | κ computed from the Gaussian-process weights (Supporting Information Table S6) |
| `src/verify.py`, `src/verify2.py` | Independent checks of Supporting Information Section S10 |
| `src/v2/qlab.py` | General Pauli-Hamiltonian engine for any small molecule: Löwdin integrals, Jordan–Wigner map, ground states, eq 1 gradients, qubit-wise and fully commuting grouping, exact single-shot covariances (SI S11) |
| `src/v2/nh3.py`, `src/v2/gp2.py` | Ammonia coordinates, Jacobian and hydrogen permutations; GP for d coordinates with a permutation-symmetrized kernel |
| `src/v2/water_schemes.py`, `src/v2/gen_nh3.py` | Measurement schemes S0, S1, S2w, S2 for water; ammonia labels (exact, CCSD(T), shot covariances) |
| `src/v2/grid_v2.py`, `src/v2/grid_lowM.py`, `src/v2/lawfit.py`, `src/v2/make_numbers.py` | Learning grids with Gaussian emulation, cost-law fits, numbers quoted in the text |
| `src/v2/observable_limits.py` | Smallest single-shot spread of each label (SI Section S13, Table S16) |
| `src/v2/circuit_demo.py`, `src/v2/bias_formalism.py` | Measurement circuits applied to the exact state (SI S14, Figure S2); Fisher-information formalism for noise and bias (SI S15, Figure S3, Tables S17–S18) |
| `src/v2/noise_model.py`, `noise_prep.py`, `noise_grid.py` | Realistic noise (sparse Pauli–Lindblad state-preparation noise, readout errors) and mitigation (readout correction, PEC, ZNE): bias floors, thresholds and eq 3 with overheads (SI S16, Figure S4, Tables S19–S20); `noise_prep.py` writes `data/v2/noise_pool.pkl` (147 MB, not included) |
| `data/v2/*.pkl` | Water scheme covariances; ammonia labels |
| `results/v2/*.json` | Results of SI Sections S11 and S12 (grids, fits, scheme and shadow spreads, ammonia summary, `v2_numbers.json`) |
| `data/*.pkl` | Native data files read by the scripts (see "Data") |
| `data/npz/*.npz` | The same data in portable NumPy format (no Python objects; load with `numpy.load`) |
| `results/*.json` | All numerical results reported in the Letter and Supporting Information |
| `figs/` | Figures 1–4, Figures S1–S8 and the TOC graphic |
| `hardware/` | IBM Quantum hardware pilot (SI Section S19): job preparation, submission, analysis; `make_figS7.py` reproduces Figure S7 and the S19 numbers from the saved counts |
| `data/hardware/*.json` | Measured counts of the seven IBM jobs (ibm_fez, 15 December 2026); job identifiers in SI Section S19 |
| `results/hardware/` | Hardware reports and summaries; `figS7_numbers.json` |

## Data
Units: energies in hartree (E_h); coordinates q = (r₁ [Å], r₂ [Å], θ [rad]); gradients dE/dq in E_h/Å and E_h/rad.

`data/npz/finite_shot_labels.npz` — 1,200 training geometries (the native files are `pool_a.pkl` + `pool_b.pkl`):
- `q` (1200, 3); `E_exact` (1200); `grad_exact` (1200, 3); `gap` (1200), the gap to the first excited state in the sector
- `c_identity`, `dc_identity`: identity Pauli coefficient (nuclear repulsion and constants) and its gradient; used for the depolarization model
- `per_shot_cov` (1200, 4, 4): single-shot covariance of [E, ∂E/∂r₁, ∂E/∂r₂, ∂E/∂θ] under the shot allocation used
- `budgets` (7): shots per geometry M = 10⁵ … 10⁸
- `E_est` (1200, 7), `grad_est` (1200, 7, 3), `cov_est` (1200, 7, 4, 4), `shots` (1200, 7): finite-shot estimates, their covariance estimated from the same samples, and the shots actually drawn

`data/npz/test_set_exact.npz` — 300 independent test geometries with exact FCI energies and gradients (same fields as above, without estimates).

`data/npz/classical_labels_training.npz`, `classical_labels_test.npz` — RHF, MP2, CCSD and CCSD(T) energies (and MP2, CCSD, CCSD(T) gradients for the first 400 training geometries) in the same basis; `converged` flags the coupled-cluster convergence.

## Reproduce
Requirements: Python 3.13 and the packages in `requirements.txt` (all open source). Run every script from the repository root:
```bash
pip install -r requirements.txt
export PYTHONPATH=src OMP_NUM_THREADS=1
python src/gen.py test 0 300 data/test.pkl
python src/gen.py pool 0 600 data/pool_a.pkl; python src/gen.py pool 600 1200 data/pool_b.pkl
python src/classical.py test 0 300 data/classical_test.pkl 0
python src/classical.py pool 0 400 data/classical_pool.pkl 1
python src/exp_noise.py
python src/exp_grid.py EF results/grid_EF.json; python src/exp_grid.py E results/grid_E.json
python src/fit_law.py; python src/exp_bias.py
python src/kappa_weights.py EF results/kappa_weights_EF.json; python src/kappa_weights.py E results/kappa_weights_E.json
python src/exp_valid.py exact,1e7,1e7,1e8 400,200,400,400
python hardware/make_figS7.py; python src/make_figs.py; python src/make_fig1.py; python src/make_figS8.py
python src/verify.py; python src/verify2.py
```
For Sections S11 and S12 (Gaussian emulation; the Pauli map is built and cached in `$CS_WORKDIR/.cache/v2`, default `/tmp`):
```bash
python src/v2/water_schemes.py; python src/v2/gen_nh3.py
python src/v2/grid_v2.py water S2; python src/v2/grid_v2.py water S0; python src/v2/grid_v2.py nh3 S0; python src/v2/grid_lowM.py
python src/v2/make_numbers.py; python src/v2/observable_limits.py; python src/v2/circuit_demo.py; python src/v2/bias_formalism.py
python src/v2/noise_prep.py; python src/v2/noise_grid.py floor; python src/v2/noise_grid.py budget
```
The fit files `water_law_v2.json` and `nh3_law.json` were produced with `lawfit.law()` from the grid files, and the summary files (`water_schemes_summary.json`, `water_shadows.json`, `nh3_summary.json`) from the label files, in an interactive session; their fields are named after the quantities in SI Tables S12–S15.

Random seeds are fixed. To regenerate only the figures and fits from the deposited results, run the last three lines. On a 2-core virtual machine the full workflow takes a few hours; generating the labels is the longest step.

## Software
Python 3.13.18, PySCF 2.15.1, OpenFermion 1.8.1, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2. No commercial software was used. The Psi4 and crawdad comparisons in `verify.py` use published reference values; neither program is required.

## Scope
Minimal-basis FCI reference; ideal state preparation (exact ground states); only shot noise and global depolarization are modeled. σ₁ and κ must be measured anew for other systems.

## License
Code: MIT License (`LICENSE`). Data and results: Creative Commons Attribution 4.0 International (`LICENSE-DATA`). Please cite the Letter and this archive (`CITATION.cff`).

## v1.5.0 additions (SI Sections S17 and S18)

`src/h2_scaling/`
- `h2engine.py` – H2/STO-3G engine (4 qubits, Löwdin basis, Jordan–Wigner, 9 QWC settings, Hellmann–Feynman gradients, multinomial shot sampling with shot-estimated covariances).
- `gen.py` – 400 pool bond lengths in [0.5, 2.0] Å with labels at M = 1e3–1e6, and 147 test bond lengths (`python3 gen.py 1 data.pkl`).
- `gp1d.py` – gradient-enhanced GP in one coordinate.
- `grid.py` – learning grid (`python3 grid.py est grid_est.json`; `true` uses the exact covariances).
- `law.py` – κ, slopes and total-shot thresholds (`python3 law.py grid_est.json law_est.json`).
- `covtest.py`, `shots_demo.py` – covariance test and shot demonstrations.
- `scaling.py` – exact σ1 and Pauli one-norm λ for molecules and hydrogen chains near equilibrium (`python3 scaling.py out.json H2 LiH HF H2O NH3 CH4 N2 'C2H4*' 'C2H6*'`; a trailing `*` computes λ only).
- `figs_new.py` – Figures S5 and S6.

Results are in `results/h2_scaling/` (forces in `grid_*_cart.json` are Cartesian RMSE, as in the Letter); the H2 label pool is `data/h2/h2_pool_test.pkl`.


## IBM hardware pilot (Supporting Information Section S19)
The counts of every job are in `data/hardware/`, and the inputs (Pauli coefficients, derivative coefficients, circuits parameters) in `hardware/inputs/`. To reproduce Figure S7 and all numbers of Section S19 without any QPU access:

```
python hardware/make_figS7.py
```

To repeat the experiments on IBM Quantum hardware, follow `hardware/README.md` (steps 0–5). The IBM API key is never stored in this repository: `step0_save_account.py` saves it in the local Qiskit configuration of the user's own computer.

## Citation
Please cite the Letter and this archive (Zenodo DOI in `CITATION.cff` after release).

## Changes in this release

v2.0.0 (19 December 2026): title of the Letter updated; new TOC graphic (`figs/TOC_graphic.png`); Figure 1 now shows the H₂ case (hardware labels and the shot-budget law; `src/make_fig1.py`); the former water panels of Figure 1 are Figure S8 (`src/make_figS8.py`; the earlier script is kept as `src/make_fig1_v1_water_panels.py`); Figures 2–4 are redrawn with larger in-panel text. Numbers and data are unchanged.
