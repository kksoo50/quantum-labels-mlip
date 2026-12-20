"""Figure 1 of the Letter: the H2 case.
(a) concept; (b) H2 labels measured on IBM ibm_fez and the GP curve; (c) GP error versus total shots T,
emulated (4 qubits, N = 20-160) and measured (1 and 4 qubits, subsampled).
Run from the repository root:  python src/make_fig1.py  [output.png]
The previous Figure 1 (water label noise) is now Figure S8, drawn by src/make_figS8.py."""
import json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'hardware'))
import h2law
D = lambda *p: os.path.join(ROOT, *p)
ld = lambda *p: json.load(open(D(*p)))
OUT = sys.argv[1] if len(sys.argv) > 1 else D('figs', 'Figure1.png')

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'xtick.direction': 'out', 'ytick.direction': 'out', 'legend.frameon': False, 'savefig.dpi': 400,
                     'savefig.bbox': 'tight', 'pdf.fonttype': 42})
NAVY, ORA, BLUE, RED, GREY = '#1f4e79', '#d55e00', '#2e86c1', '#a93226', '#6B6B6B'
EPS = 1.594

# ---------- data ----------
D1, c1 = ld('hardware', 'inputs', 'h2q1_inputs.json'), ld('data', 'hardware', 'h2q1_counts.json')
D4, c4 = ld('hardware', 'inputs', 'h2_inputs.json'), ld('data', 'hardware', 'h2_counts.json')
r1, _ = h2law.labels(D1, c1); r4, _ = h2law.labels(D4, c4)
e1, f1, p1 = h2law.gp_error(D1, r1)
hw = ld('results', 'hardware', 'figS7_numbers.json')          # subsampling curves written by hardware/make_figS7.py
R = ld('results', 'h2_scaling', 'grid_est_cart.json'); L = ld('results', 'h2_scaling', 'law_est.json'); s1 = L['sigma1']

def agg(grad):
    a = defaultdict(list)
    for r in R:
        if r['grad'] == grad and r['M'] != 'exact' and r['N'] >= 20: a[(r['N'], r['M'])].append(r)
    return [dict(N=N, T=N * np.mean([x['spg'] for x in v]), E=np.mean([x['rel_E'] for x in v])) for (N, M), v in a.items()]
EF, EO = agg(True), agg(False)

# ---------- figure ----------
fig = plt.figure(figsize=(7.0, 5.2))
gs = fig.add_gridspec(2, 2, height_ratios=[0.62, 1.5], hspace=0.30, wspace=0.34)
ax0 = fig.add_subplot(gs[0, :]); ax0.set_xlim(0, 10); ax0.set_ylim(0, 2.6); ax0.axis('off')
def box(x, y, w, h, txt, fc):
    ax0.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.05', fc=fc, ec='#333', lw=0.8))
    ax0.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=8)
def arrow(x1, x2, y):
    ax0.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle='-|>', mutation_scale=10, lw=1, color='#333'))
box(0.05, 0.75, 2.2, 1.35, 'Quantum processor\nprepares the ground\nstate at $N$ geometries', '#dbe9f6')
box(2.75, 0.75, 2.75, 1.35, '$M$ shots per geometry give\nthe energy and every force\nfrom the same record', '#fdebd0')
box(6.0, 0.75, 2.2, 1.35, 'Classical ML potential\ntrained on the\nnoisy labels', '#e5f4e4')
box(8.7, 0.75, 1.25, 1.35, 'MD,\nspectra,\nbarriers', '#efedff')
for x1, x2 in ((2.25, 2.75), (5.5, 6.0), (8.2, 8.7)): arrow(x1, x2, 1.42)
ax0.text(5.0, 0.22, 'Error of the learned surface: $\\varepsilon \\approx \\sigma_1\\sqrt{\\kappa/T}$, with $T = NM$ total shots; '
         'device bias sets a floor.', ha='center', fontsize=8)

b = fig.add_subplot(gs[1, 0])
t = D1['test']; Rt = np.array([x['R'] for x in t]); Et = np.array([x['E'] for x in t])
b.plot(Rt, Et, 'k-', lw=1.3, label='exact (FCI)')
b.errorbar([r['R'] for r in r4], [r['cor']['E'] for r in r4], [np.sqrt(r['cor']['cov'][0, 0]) for r in r4], fmt='s', ms=3.5,
           c=RED, mfc='white', lw=0.8, label='ibm_fez, 4 qubits')
b.errorbar([r['R'] for r in r1], [r['cor']['E'] for r in r1], [np.sqrt(r['cor']['cov'][0, 0]) for r in r1], fmt='o', ms=3.5,
           c=BLUE, lw=0.8, label='ibm_fez, 1 qubit')
b.plot(Rt, p1, '--', c=NAVY, lw=1.1, label='GP from 1-qubit labels')
b.set_ylim(-1.33, -0.88); b.set_xlim(0.4, 2.1)
b.set_xlabel('H–H distance, $R$ (Å)'); b.set_ylabel('Energy ($E_h$)'); b.legend(loc='lower right', handlelength=1.6)

c = fig.add_subplot(gs[1, 1])
for rows, col, filled in ((EF, NAVY, False), (EO, ORA, True)):
    rr = sorted(rows, key=lambda r: r['T'])
    c.loglog([r['T'] for r in rr], [r['E'] for r in rr], 'o', ms=3.2, ls='none', mfc=col if filled else 'none', mec=col, mew=0.9)
Tl = np.logspace(3.4, 8.4, 30)
for k, col in ((L['EF']['kappa'], NAVY), (L['E']['kappa'], ORA)): c.loglog(Tl, np.sqrt(k * s1 ** 2 / Tl) * 1e3, c=col, lw=1.1)
for key, col, mk in (('h2_1q_curve', BLUE, 'D'), ('h2_4q_curve', RED, 's')):
    cur = hw[key]; c.loglog([q['T'] for q in cur], [1e3 * q['rmse'] for q in cur], mk + '-', c=col, ms=3.5, lw=1.1, mfc='white' if mk == 's' else col)
c.axhline(EPS, c='k', lw=0.7, ls=':'); c.text(2.2e8, EPS * 1.12, '1 kcal/mol', fontsize=7.5, ha='right', va='bottom')
c.set_xlim(2e3, 3e8); c.set_ylim(0.05, 3000); c.set_yticks([0.1, 1, 10, 100])
c.set_xlabel('Total shots, $T = NM$'); c.set_ylabel('Relative-energy error (m$E_h$)')
h = [Line2D([], [], marker='o', ls='-', c=NAVY, mfc='none', ms=3.5, label='emulated, energy + force labels'),
     Line2D([], [], marker='o', ls='-', c=ORA, mfc=ORA, ms=3.5, label='emulated, energy labels only'),
     Line2D([], [], marker='D', ls='-', c=BLUE, ms=3.5, label='ibm_fez, 1 qubit'),
     Line2D([], [], marker='s', ls='-', c=RED, mfc='white', ms=3.5, label='ibm_fez, 4 qubits (bias floor)')]
c.legend(handles=h, loc='upper right', handlelength=1.8, borderaxespad=0.3)
for a, l in ((ax0, 'a'), (b, 'b'), (c, 'c')):
    a.set_title(f'({l})', loc='left', fontsize=9, fontweight='bold')
fig.savefig(OUT); plt.close(fig)
print(f'wrote {OUT}; 1-qubit GP error {1e3*e1:.2f} mEh; kappa EF {L["EF"]["kappa"]:.2f}, E-only {L["E"]["kappa"]:.1f}')
