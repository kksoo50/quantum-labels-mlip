# Figures 2-4 of the Letter. Run from the repository root: python src/make_figs.py
# (Figure 1 is drawn by make_fig1.py.)
import json, os, sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figures import *
# Type sizes for a 7-inch-wide figure: 9 pt axis labels, 8 pt legends and annotations, 7.5 pt tick labels.
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'xtick.direction': 'out', 'ytick.direction': 'out', 'legend.frameon': False, 'savefig.dpi': 400,
                     'savefig.bbox': 'tight', 'pdf.fonttype': 42})
law = json.load(open('results/law.json')); B = json.load(open('results/bias.json')); V = json.load(open('results/valid.json'))
n = json.load(open('results/noise.json'))
def letters(axs):
    for a, L in zip(axs, 'ab'): a.set_title(f'({L})', loc='left', fontsize=9, fontweight='bold')
# Figure 2
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.9)); fig2(ax[0], law, 'rel_E'); fig2(ax[1], law, 'rmse_F'); letters(ax)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8, ncol=4, loc='lower center', frameon=False, columnspacing=1.0, handlelength=2.0)
fig.tight_layout(rect=(0, 0.16, 1, 1)); fig.savefig('figs/Figure2.png'); plt.close(fig)
# Figure 3
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.6), gridspec_kw=dict(width_ratios=[1.15, 1])); fig3(ax[0], B); fig3b(ax[1], B); letters(ax)
fig.tight_layout(); fig.savefig('figs/Figure3.png'); plt.close(fig)
# Figure 4
TstarF = law['EF']['TstarF_min']; Mca = law['M_ca']; sg = n['per_shot_sd_mean'][1]
costs = {'On-the-fly quantum MD\n($10^5$ steps, forces to\n1 kcal/mol/Å each step)': 1e5 * (sg / 1.6e-3) ** 2,
         'ML potential from\nchemically accurate\nlabels ($N$ = 100)': 100 * Mca,
         'This work: noisy energies\n+ forces from one record': TstarF}
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw=dict(width_ratios=[1.05, 1]))
V['models'] = [m for m in V['models'] if m['M'] == 1e7 and m['N'] == 400] + [m for m in V['models'] if not (m['M'] == 1e7 and m['N'] == 400)]
fig4(ax, V, costs); letters(ax); fig.tight_layout(); fig.savefig('figs/Figure4.png'); plt.close(fig)
json.dump({k.replace('\n', ' '): v for k, v in costs.items()}, open('results/costs.json', 'w'), indent=1); print(costs)
