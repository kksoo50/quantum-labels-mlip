"""Step 4: analyse the saved counts (no QPU time). Writes results/report.txt, results/summary.json and figures.

    python step4_analyze.py            (results of the real QPU runs)
    python step4_analyze.py --local    (results of the rehearsal)
"""
import json, os, math
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import qpilot as Q, runtime_util as RU
from gp1d import GP1

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results' + ('_local' if RU.is_local() else ''))
os.makedirs(OUT, exist_ok=True)
L = {e['tag']: e for e in RU.log() if e.get('local') == RU.is_local()}
lines = []; summary = {}
def say(s=''): print(s); lines.append(s)
say(f'IBM pilot analysis{" (LOCAL REHEARSAL, noise model only)" if RU.is_local() else ""}')
# ------------------------------------------------------------------ H2
f = os.path.join(RU.WORK, 'h2_counts.json')
if os.path.exists(f):
    D = Q.load('h2'); counts = json.load(open(f)); ng = len(D['groups'])
    U, err = Q.readout_weights(counts[-2:], 4)
    say(f'\nH2: readout errors P(1|0), P(0|1) per qubit: ' + ', '.join(f'({a:.3f}, {b:.3f})' for a, b in err))
    rows = []
    for i, g in enumerate(D['geoms']):
        cl = counts[i * ng:(i + 1) * ng]
        raw = Q.estimate(cl, D, g); cor = Q.estimate(cl, D, g, U)
        rows.append(dict(R=g['R'], E=g['E'], dE=g['dE'], E_raw=raw['E'], E_cor=cor['E'], dE_raw=raw['grad'][0], dE_cor=cor['grad'][0],
                         cov_cor=cor['cov'], cov_raw=raw['cov'], shots=cor['shots'], sigma1_raw=raw['sigma1']))
    R = np.array([r['R'] for r in rows]); E = np.array([r['E'] for r in rows]); G = np.array([r['dE'] for r in rows])
    T = sum(r['shots'] for r in rows)
    say(f'H2: {len(rows)} geometries, {T:,} shots for labels (+ calibration). Errors of the labels (hardware - exact):')
    say('    R (A)   E_raw-E  E_cor-E  [mEh]   sd(E)   dE_raw-dE  dE_cor-dE [mEh/A]  sd(dE)')
    for r in rows:
        sdE = math.sqrt(r['cov_cor'][0][0]) * 1e3; sdG = math.sqrt(r['cov_cor'][1][1]) * 1e3
        say(f'   {r["R"]:.3f}  {1e3*(r["E_raw"]-r["E"]):8.1f} {1e3*(r["E_cor"]-r["E"]):8.1f}        {sdE:6.1f}   {1e3*(r["dE_raw"]-r["dE"]):8.1f}  {1e3*(r["dE_cor"]-r["dE"]):8.1f}          {sdG:6.1f}')
    test = D['test']; Rt = np.array([t['R'] for t in test]); Et = np.array([t['E'] for t in test]); Gt = np.array([t['dE'] for t in test])
    res = {}
    for lab, ek, gk, ck in (('raw', 'E_raw', 'dE_raw', 'cov_raw'), ('readout-corrected', 'E_cor', 'dE_cor', 'cov_cor')):
        e = np.array([r[ek] for r in rows]); gg = np.array([r[gk] for r in rows]); cv = np.array([r[ck] for r in rows])
        m = GP1(True).fit(R, e, gg, cv); pe, pg = m.predict(Rt)
        bias = e - E
        res[lab] = dict(mean_bias_mEh=1e3 * bias.mean(), sd_bias_mEh=1e3 * bias.std(), rel_rmse_mEh=1e3 * np.std(pe - Et),
                        max_rel_mEh=1e3 * np.max(np.abs(pe - Et - (pe - Et).mean())), force_rmse_cart_mEhA=1e3 * np.sqrt(np.mean((pg - Gt) ** 2)) / math.sqrt(3),
                        pred=pe.tolist(), predG=pg.tolist())
        say(f'H2 GP potential from {lab} labels: relative-energy RMSE {res[lab]["rel_rmse_mEh"]:.2f} mEh (1 kcal/mol = 1.59), '
            f'max {res[lab]["max_rel_mEh"]:.2f} mEh; Cartesian force RMSE {res[lab]["force_rmse_cart_mEhA"]:.2f} mEh/A; '
            f'label bias mean {res[lab]["mean_bias_mEh"]:.1f} mEh, spread {res[lab]["sd_bias_mEh"]:.1f} mEh')
    u = L.get('h2', {}).get('usage_s')
    if u: say(f'H2 job QPU usage: {u:.1f} s for {L["h2"]["executions"]:,} shots ({1e3*u/L["h2"]["executions"]:.3f} ms per shot including overheads)')
    summary['h2'] = dict(rows=rows, gp={k: {kk: vv for kk, vv in v.items() if kk not in ('pred', 'predG')} for k, v in res.items()}, usage_s=u)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(Rt, Et, 'k-', lw=1.2, label='exact (FCI)')
    ax[0].plot(Rt, res['readout-corrected']['pred'], '-', c='#1f4e79', lw=1.2, label='GP from hardware labels')
    ax[0].errorbar(R, [r['E_cor'] for r in rows], [math.sqrt(r['cov_cor'][0][0]) for r in rows], fmt='o', c='#d55e00', ms=4, label='hardware labels (readout-corrected)')
    ax[0].plot(R, [r['E_raw'] for r in rows], 'x', c='0.5', ms=5, label='hardware labels (raw)')
    ax[0].set_xlabel('R (Å)'); ax[0].set_ylabel('E (Eh)'); ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(Rt, 1e3 * (np.array(res['readout-corrected']['pred']) - Et), c='#1f4e79', lw=1.2, label='GP − exact')
    ax[1].plot(R, 1e3 * (np.array([r['E_cor'] for r in rows]) - E), 'o', c='#d55e00', ms=4, label='label − exact')
    ax[1].axhspan(-1.594, 1.594, color='#009e73', alpha=0.15, lw=0, label='±1 kcal/mol')
    ax[1].set_xlabel('R (Å)'); ax[1].set_ylabel('error (mEh)'); ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'h2_hardware.png'), dpi=200); plt.close(fig)
# ------------------------------------------------------------------ H2O
W = Q.load('water'); wres = {}
for g in W['geoms']:
    tag = f'water_{g["name"]}'; f = os.path.join(RU.WORK, f'{tag}_counts.json')
    if not os.path.exists(f): continue
    counts = json.load(open(f)); U, err = Q.readout_weights(counts[-2:], 14)
    cl = counts[:len(W['groups'])]
    raw = Q.estimate(cl, W, g); cor = Q.estimate(cl, W, g, U)
    say(f'\nH2O {g["name"]} ({W.get("scan", {}).get("state", "RHF")} determinant in the Lowdin basis, 14 qubits): {cor["shots"]:,} shots')
    say(f'  exact for this state: E = {g["E_state"]:.4f} Eh, gradient (r1, r2, theta) = {np.round(g["grad_state"], 4).tolist()}')
    for lab, r in (('raw', raw), ('readout-corrected', cor)):
        sd = math.sqrt(r['cov'][0][0]); z = (r['E'] - g['E_state']) / sd
        sdg = np.sqrt(np.diag(r['cov'])[1:])
        say(f'  {lab:18s} E = {r["E"]:.4f} ± {sd:.4f} Eh (error {1e3*(r["E"]-g["E_state"]):.0f} mEh, z = {z:.1f});  '
            f'gradient = {np.round(r["grad"], 4).tolist()} ± {np.round(sdg, 4).tolist()};  single-shot spread sigma1 = {r["sigma1"]:.1f} Eh')
    u = L.get(tag, {}).get('usage_s')
    if u: say(f'  QPU usage {u:.1f} s for {L[tag]["executions"]:,} shots ({1e3*u/L[tag]["executions"]:.3f} ms per shot)')
    wres[g['name']] = dict(raw=raw, corrected=cor, q=g['q'])
    if g['name'] == 'minimum':
        say('  at the RHF minimum the exact gradient is zero, so the measured gradient is the hardware bias plus shot noise')
    summary[tag] = dict(raw=raw, corrected=cor, E_state=g['E_state'], grad_state=g['grad_state'], E_FCI=g['E_FCI'], usage_s=u,
                        readout_errors=err)
# ------------------------------------------------------------------ H2O bond-breaking scan (UHF state): GP curve from hardware labels
if 'scan' in W and len(wres) >= 3:
    T = W['scan']['test']; names = sorted(wres, key=lambda n: wres[n]['q'][0])
    X = np.array([wres[n]['q'][0] for n in names]); Rt = np.array([t['r1'] for t in T]); Et = np.array([t['E'] for t in T])
    m = (Rt >= X.min() - 1e-9) & (Rt <= X.max() + 1e-9); Rt, Et = Rt[m], Et[m]
    say(f'\nH2O bond-breaking scan along r1 (UHF state; r2 and theta fixed): {len(X)} hardware geometries, r1 = {", ".join(f"{x:.2f}" for x in X)} A')
    say(f'  exact UHF curve over this range: rise from the lowest point to r1 = {X.max():.2f} A is {1e3*(Et[-1]-Et.min()):.0f} mEh')
    scan = {}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax[0].plot(Rt, 1e3 * (Et - Et.min()), 'k-', lw=1.2, label='exact UHF')
    for lab, col in (('raw', '#d55e00'), ('corrected', '#1f4e79')):
        E = np.array([wres[n][lab]['E'] for n in names]); G = np.array([wres[n][lab]['grad'][0] for n in names])
        cv = np.array([np.array(wres[n][lab]['cov'])[:2, :2] for n in names])
        try:
            p = GP1(True).fit(X, E, G, cv).predict(Rt)[0]
        except Exception as e:
            say(f'  GP fit on {lab} labels failed: {e}'); continue
        d = (p - p.mean()) - (Et - Et.mean()); rm = float(np.sqrt(np.mean(d ** 2)))
        bias = [1e3 * (wres[n][lab]['E'] - g0['E_state']) for n in names for g0 in W['geoms'] if g0['name'] == n]
        scan[lab] = dict(rel_rmse_mEh=1e3 * rm, label_bias_mEh=bias)
        say(f'  {lab:9s}: energy label errors (mEh) {", ".join(f"{b:.0f}" for b in bias)}; GP relative-energy RMSE over the scan {1e3*rm:.0f} mEh '
            f'(shot noise alone: about 18 mEh median)')
        ax[0].errorbar(X, 1e3 * (E - p.min()), 1e3 * np.sqrt(cv[:, 0, 0]), fmt='o', ms=3, c=col, capsize=2)
        ax[0].plot(Rt, 1e3 * (p - p.min()), '-', c=col, lw=1, label=f'GP, {lab} labels')
        ax[1].plot(Rt, 1e3 * d, '-', c=col, lw=1, label=lab)
    ax[0].set_xlabel('r1 (Å)'); ax[0].set_ylabel('E − E_min (mEh)'); ax[0].legend(frameon=False, fontsize=7)
    ax[1].axhline(0, c='k', lw=0.6); ax[1].set_xlabel('r1 (Å)'); ax[1].set_ylabel('GP − exact, mean removed (mEh)'); ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'water_scan_hardware.png'), dpi=200); plt.close(fig)
    summary['water_scan'] = scan
# ------------------------------------------------------------------ H2O stretching frequencies (RHF/STO-3G on hardware)
import freqlib as FL
if 'r1_short' in wres and 'r1_long' in wres:
    fq = W['freq']; r0, _, t0 = fq['center']; h = fq['h']; rng = np.random.default_rng(0)
    say(f'\nH2O stretching frequencies from hardware gradients at r1 = r_e -/+ {h} A (central differences, RHF/STO-3G state):')
    ref = fq['ref_stretch_only']; harm = fq['harmonic_pyscf_rhf_sto3g']
    say(f'  exact gradients, same steps:     sym {ref["sym_stretch"]:.0f} cm-1, asym {ref["asym_stretch"]:.0f} cm-1  (k_sym {ref["k_sym"]:.3f}, k_asym {ref["k_asym"]:.3f} Eh/A^2)')
    say(f'  analytic RHF/STO-3G (PySCF):     sym {harm["sym_stretch"]:.0f} cm-1, asym {harm["asym_stretch"]:.0f} cm-1 (the 0.1 A step adds about +2.5%)')
    out = {}
    for lab in ('raw', 'corrected'):
        a, b = wres['r1_short'][lab], wres['r1_long'][lab]
        fr = FL.stretch_only(a['grad'], b['grad'], h, r0, t0)
        ca = np.array(a['cov'])[1:, 1:]; cb = np.array(b['cov'])[1:, 1:]; mc = []
        for _ in range(4000):
            ga = np.array(a['grad']) + rng.multivariate_normal(np.zeros(3), ca); gb = np.array(b['grad']) + rng.multivariate_normal(np.zeros(3), cb)
            x = FL.stretch_only(ga, gb, h, r0, t0); mc.append([x['sym_stretch'], x['asym_stretch']])
        sd = np.array(mc).std(0); out[lab] = dict(fr, sd_sym=float(sd[0]), sd_asym=float(sd[1]))
        say(f'  hardware, {lab:9s}:             sym {fr["sym_stretch"]:.0f} ± {sd[0]:.0f} cm-1, asym {fr["asym_stretch"]:.0f} ± {sd[1]:.0f} cm-1  '
            f'(k_sym {fr["k_sym"]:.3f}, k_asym {fr["k_asym"]:.3f} Eh/A^2)')
    summary['water_stretch_frequencies'] = dict(reference_same_steps=ref, harmonic_pyscf=harm, hardware=out)
    if 'theta_small' in wres and 'theta_large' in wres:
        for lab in ('raw', 'corrected'):
            F = FL.hessian_from_gradients(wres['r1_short'][lab]['grad'], wres['r1_long'][lab]['grad'], wres['theta_small'][lab]['grad'],
                                          wres['theta_large'][lab]['grad'], h, fq['dtheta'])
            x = FL.frequencies(F, r0, t0)
            say(f'  full GF with the bend, {lab}: sym {x["sym_stretch"]:.0f}, bend {x["bend"]:.0f}, asym {x["asym_stretch"]:.0f} cm-1 '
                f'(exact, same steps: {fq["ref_full_gf"]["sym_stretch"]:.0f}, {fq["ref_full_gf"]["bend"]:.0f}, {fq["ref_full_gf"]["asym_stretch"]:.0f})')

say(f'\nTotal QPU time used by this pilot: {RU.used_seconds():.0f} s')
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=float)
open(os.path.join(OUT, 'report.txt'), 'w').write('\n'.join(lines) + '\n')
print(f'\nSaved {OUT}/report.txt, summary.json and the figures (h2_hardware.png, water_scan_hardware.png)')
