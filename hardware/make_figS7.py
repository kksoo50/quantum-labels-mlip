"""Figure S7 and the numbers of Supporting Information Section S19 from the saved IBM counts.
Run from the repository root:  python hardware/make_figS7.py
Reads data/hardware/*.json and hardware/inputs/*.json; writes figs/FigureS7.png and results/hardware/figS7_numbers.json."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'hardware'))
import qpilot as Q, h2law
D = lambda *p: os.path.join(ROOT, *p)
ld = lambda *p: json.load(open(D(*p)))
# H2: one qubit (job dcgif4go52fc738420l0) and four qubits (job dcgcikism80s73drut8g)
D1, c1 = ld('hardware', 'inputs', 'h2q1_inputs.json'), ld('data', 'hardware', 'h2q1_counts.json')
D4, c4 = ld('hardware', 'inputs', 'h2_inputs.json'), ld('data', 'hardware', 'h2_counts.json')
r1, _ = h2law.labels(D1, c1); r4, _ = h2law.labels(D4, c4)
e1, f1, p1 = h2law.gp_error(D1, r1); e4, f4, p4 = h2law.gp_error(D4, r4)
cur1 = h2law.budget_curve(D1, c1, reps=20); cur4 = h2law.budget_curve(D4, c4, reps=12)
sd1 = np.array([np.sqrt(r['cor']['cov'][0, 0]) for r in r1])
off = np.array([r['cor']['E'] - r['E'] for r in r1]); wm = np.sum(off / sd1**2) / np.sum(1 / sd1**2); wse = 1 / np.sqrt(np.sum(1 / sd1**2))
# water: UHF determinant, readout-corrected and rescaled by the shrink factor of the measured electron number
W = ld('hardware', 'inputs', 'water_inputs.json'); geo = {g['name']: g for g in W['geoms']}; wt = np.array([len(p) for p in W['paulis']])
wat = []
for name in ['r1_0.85', 'r1_0.99', 'r1_1.20', 'r1_1.50', 'r1_2.00', 'r1_2.50']:
    cl = ld('data', 'hardware', f'water_{name}_counts.json'); g = geo[name]
    U, _ = Q.readout_weights(cl[-2:], 14); est = Q.estimate(cl[:len(W['groups'])], W, g, U)
    keys = list(cl[0]); n = np.array([cl[0][k] for k in keys], float); b = np.array([[int(k[-1 - q]) for q in range(14)] for k in keys])
    V = np.array(U)[np.arange(14)[None, :], b]; fN = (V.sum(1) @ (n / n.sum())) / -6       # exact sum of Z = 14 - 2*10 = -6
    c = np.array(g['c']); cI = c[wt == 0].sum(); Eres = cI + (est['E'] - cI) / fN
    wat.append((g['q'][0], est['E'] - g['E_state'], Eres - g['E_state'], np.sqrt(est['cov'][0][0]), fN))
wat = np.array(wat)
json.dump(dict(h2_1q_gp_rel_rmse_mEh=1e3 * e1, h2_1q_grad_rmse_mEhA=1e3 * f1, h2_4q_gp_rel_rmse_mEh=1e3 * e4,
               h2_1q_weighted_offset_mEh=[1e3 * wm, 1e3 * wse], h2_1q_curve=cur1, h2_4q_curve=cur4,
               water=[dict(r1=w[0], err_readout_Eh=w[1], err_rescaled_Eh=w[2], sd_Eh=w[3], f_N=w[4]) for w in wat]),
          open(D('results', 'hardware', 'figS7_numbers.json'), 'w'), indent=1)
print(f'H2 1 qubit: GP {1e3*e1:.2f} mEh; 4 qubits: {1e3*e4:.2f} mEh; water rescaled errors (Eh): {np.round(wat[:, 2], 3)}')
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'axes.titlelocation': 'left'})
BLUE, ORANGE, TEAL, GREY = '#1f4e79', '#d55e00', '#00796b', '#6B6B6B'
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.05, 1, 1]))
t = D1['test']; Rt = np.array([x['R'] for x in t]); Et = np.array([x['E'] for x in t])
a = ax[0]; a.plot(Rt, Et, 'k-', lw=1.2, label='exact (FCI)')
a.errorbar([r['R'] for r in r4], [r['cor']['E'] for r in r4], [np.sqrt(r['cor']['cov'][0, 0]) for r in r4], fmt='s', ms=3, c=ORANGE, mfc='white', lw=0.8, label='4 qubits')
a.errorbar([r['R'] for r in r1], [r['cor']['E'] for r in r1], sd1, fmt='o', ms=3, c=BLUE, lw=0.8, label='1 qubit')
a.plot(Rt, p1, '--', c=BLUE, lw=0.9, label='GP, 1-qubit labels')
a.set_ylim(-1.33, -0.90); a.set_xlim(0.4, 2.1); a.set_xlabel('H–H distance R (Å)'); a.set_ylabel('energy (E$_h$)'); a.set_title('H$_2$ labels from ibm_fez')
a.legend(loc='lower right', handlelength=1.6)
b = ax[1]
for cur, col, mk, lab in ((cur4, ORANGE, 's', '4 qubits'), (cur1, BLUE, 'o', '1 qubit')):
    T = np.array([c['T'] for c in cur]); e = 1e3 * np.array([c['rmse'] for c in cur])
    b.errorbar(T, e, [e - 1e3 * np.array([c['q16'] for c in cur]), 1e3 * np.array([c['q84'] for c in cur]) - e], fmt=mk + '-', ms=3.5, lw=0.9, c=col, mfc='white' if mk == 's' else col, label=lab)
T1 = np.array([c['T'] for c in cur1]); b.plot(T1, 1e3 * cur1[2]['rmse'] * np.sqrt(T1[2] / T1), ':', c=GREY, lw=1, label='slope −1/2')
b.axhline(1.594, c=TEAL, lw=0.8, ls='--'); b.text(2.9e5, 1.594 * 1.1, '1 kcal/mol', color=TEAL, fontsize=7, va='bottom', ha='right')
b.set_xscale('log'); b.set_yscale('log'); b.set_xlabel('label shots T'); b.set_ylabel('GP error (mE$_h$)')
b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v/1e3:g}k')); b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
b.set_xlim(2e3, 3e5); b.set_ylim(0.3, 40); b.set_title('Shot noise vs bias floor'); b.legend(loc='center right', bbox_to_anchor=(1.0, 0.62))
c = ax[2]; x = wat[:, 0]
c.errorbar(x, wat[:, 1], wat[:, 3], fmt='s', ms=3.5, c=GREY, lw=0.8, label='readout-corrected')
c.errorbar(x, wat[:, 2], wat[:, 3], fmt='^', ms=3.5, c=TEAL, lw=0.8, label='+ symmetry rescaling')
c.axhline(0, c='k', lw=0.6); c.axhspan(0, 0.134, color=TEAL, alpha=0.12, lw=0); c.text(2.55, 0.134, 'UHF curve depth', fontsize=7, ha='right', va='bottom', color=GREY)
c.set_xlabel('O–H distance r$_1$ (Å)'); c.set_ylabel('label − exact (E$_h$)'); c.set_title('H$_2$O labels, 14 qubits'); c.legend(loc='center right'); c.margins(0.06)
for i, L in enumerate('abc'): ax[i].text(-0.18, 1.02, L, transform=ax[i].transAxes, fontsize=10, fontweight='bold', va='bottom')
fig.tight_layout(w_pad=1.4); fig.savefig(D('figs', 'FigureS7.png'), dpi=400, bbox_inches='tight'); print('wrote figs/FigureS7.png')
