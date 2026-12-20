"""Figure S8 (formerly panels b and c of Figure 1): label errors of water versus shots per geometry, and the
reliability of the shot covariances. Run from the repository root:  python src/make_figS8.py [output.png]"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, os.path.join(ROOT, 'src'))
from figures import C, EPS
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'figs', 'FigureS8.png')
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
n = json.load(open('results/noise.json')); L = n['levels']
M = np.array([v['shots_mean'] for v in L.values()]); e = np.array([v['rms_dE_mEh'] for v in L.values()])
g = np.array([v['rms_dG_mEh'] for v in L.values()])
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
a = ax[0]
a.loglog(M, e, 'o-', c=C[0], ms=3.5, label='energy')
for k, lab, mk in ((0, r'$\partial E/\partial r_1$', 's'), (2, r'$\partial E/\partial\theta$', '^')):
    a.loglog(M, g[:, k], mk + '-', c=C[4 + k // 2], ms=3.5, label=lab + ' (same shots)')
fd = n['fd_h0.01']['sd_per_shot'] * 1e3 / np.sqrt(M)
a.loglog(M, fd, '--', c='gray', lw=1.1, label='finite differences\n($h$ = 0.01 Å, 7× shots)')
a.axhline(EPS, c='k', lw=0.6, ls=':'); a.text(M[0] * 1.1, EPS * 1.15, '1 kcal/mol', fontsize=7.5)
a.set_xlabel('Shots per geometry, $M$'); a.set_ylabel('Label error (m$E_h$, m$E_h$/Å, m$E_h$/rad)')
a.set_ylim(0.6, 3e5); a.legend(loc='upper right')
b = ax[1]
b.semilogx(M, [v['z_E_sd'] for v in L.values()], 'o-', c=C[0], ms=3.5, label='energy')
for k, mk in ((0, 's'), (2, '^')):
    b.semilogx(M, [v['z_G_sd'][k] for v in L.values()], mk + '-', c=C[4 + k // 2], ms=3.5,
               label=[r'$\partial E/\partial r_1$', '', r'$\partial E/\partial\theta$'][k])
b.axhline(1, c='k', lw=0.6, ls=':'); b.set_ylim(0.8, 1.3)
b.set_xlabel('Shots per geometry, $M$'); b.set_ylabel('s.d. of (error / predicted error)'); b.legend(loc='upper right')
for A, l in zip(ax, 'ab'): A.set_title(f'({l})', loc='left', fontsize=9, fontweight='bold')
fig.tight_layout(); fig.savefig(OUT); plt.close(fig); print('wrote', OUT)
