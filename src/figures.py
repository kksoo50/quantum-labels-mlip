import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.linewidth':0.8,'xtick.major.width':0.8,'ytick.major.width':0.8,'legend.frameon':False})
EPS=1.6; C=['#1f4e79','#2e86c1','#5dade2','#a9cce3','#d35400','#e59866','#7d3c98','#27ae60','#c0392b']
def fig1b(ax):
    n=json.load(open('results/noise.json')); L=n['levels']
    M=np.array([v['shots_mean'] for v in L.values()]); e=np.array([v['rms_dE_mEh'] for v in L.values()]); g=np.array([v['rms_dG_mEh'] for v in L.values()])
    ax.loglog(M,e,'o-',c=C[0],ms=3,label='energy')
    for k,lab,mk in ((0,r'$\partial E/\partial r_1$','s'),(2,r'$\partial E/\partial\theta$','^')):
        ax.loglog(M,g[:,k],mk+'-',c=C[4+k//2],ms=3,label=lab+' (same shots)')
    fd=n['fd_h0.01']['sd_per_shot']*1e3/np.sqrt(M)
    ax.loglog(M,fd,'--',c='gray',lw=1,label='finite differences\n(h = 0.01 Å, 7× shots)')
    ax.axhline(EPS,c='k',lw=0.6,ls=':'); ax.text(M[0]*1.1,EPS*1.15,'1 kcal/mol',fontsize=6.5)
    ax.set_xlabel('Shots per geometry, $M$'); ax.set_ylabel('Label error (mE$_h$, mE$_h$/Å, mE$_h$/rad)')
    ax.legend(fontsize=6,loc='center right')
def fig2(ax, law, key='rel_E'):
    R = law['EF']['table']; Ns = sorted({r['N'] for r in R if r['N'] >= 50})
    cm = plt.cm.viridis(np.linspace(0, 0.9, len(Ns)))
    for c, N in zip(cm, Ns):
        rr = sorted([r for r in R if r['N'] == N and r['M'] != 'exact'], key=lambda r: r['T'])
        ax.loglog([r['T'] for r in rr], [r[key] for r in rr], 'o-', c=c, ms=3, lw=1.1, label=f'$N$ = {N}')
    RE = law['E']['table']
    for N in (400, 1200):
        rr = sorted([r for r in RE if r['N'] == N and r['M'] != 'exact'], key=lambda r: r['T'])
        ax.loglog([r['T'] for r in rr], [r[key] for r in rr], 'x--', c='gray' if N == 400 else 'k', ms=3.5, lw=0.9,
                  label=f'energy-only labels, $N$ = {N}')
    T = np.logspace(6.8, 11.3, 50)
    if key == 'rel_E':
        k = law['EF']['kappa_median']; s1 = law['sigma1_E_Eh']
        ax.loglog(T, s1 * np.sqrt(k / T) * 1e3, 'r-', lw=1.3, alpha=0.6, label=r'$\sigma_1\sqrt{\kappa/T}$, $\kappa$ = %.2f' % k)
        ax.axvline(law['M_ca'], c='r', lw=0.7, ls='--')
        ax.text(law['M_ca'] * 1.25, 0.03, 'shots for one\nchemically accurate\nsingle-point energy', fontsize=7.5,
                color='#b03a2e', va='bottom', ha='left')
        ax.set_ylabel('Relative-energy error (mE$_h$)')
    else:
        ax.set_ylabel('Force error (mE$_h$/Å)')
    ax.axhline(EPS, c='k', lw=0.7, ls=':'); ax.set_xlabel('Total shots, $T = NM$')

def fig3(ax, B):
    runs = B['runs']
    srcs = [('FCI 1e+06 shots', C[2], 'o-', 'FCI, $10^6$ shots/geom.'), ('FCI 1e+07 shots', C[0], 'o-', 'FCI, $10^7$ shots/geom.'),
            ('CCSD(T)', C[4], 's--', 'CCSD(T) (exact labels)'), ('CCSD', C[5], 's--', 'CCSD (exact labels)'),
            ('MP2', C[6], 's--', 'MP2 (exact labels)'), ('depolarized p=0.001, 1e7 shots', C[7], '^-', 'depolarized, $p=10^{-3}$'),
            ('depolarized p=0.01, 1e7 shots', C[8], '^-', 'depolarized, $p=10^{-2}$')]
    for key, c, st, lab in srcs:
        Ns = sorted({r['N'] for r in runs if r['source'] == key})
        y = [np.mean([r['rel_E'] for r in runs if r['source'] == key and r['N'] == N]) for N in Ns]
        ax.loglog(Ns, y, st, c=c, ms=3.5, lw=1.1, label=lab)
    ax.axhline(EPS, c='k', lw=0.7, ls=':'); ax.text(400, EPS * 1.1, '1 kcal/mol', fontsize=7.5, ha='right', va='bottom')
    ax.set_xlabel('Training geometries, $N$'); ax.set_ylabel('Relative-energy error vs. FCI (mE$_h$)')
    ax.set_xticks([25, 50, 100, 200, 400]); ax.set_xticklabels(['25', '50', '100', '200', '400'])
    ax.set_ylim(0.1, 6000); ax.set_yticks([0.1, 1, 10, 100]); ax.minorticks_off()
    ax.legend(fontsize=8, loc='upper right', ncol=2, handlelength=1.8, columnspacing=0.8, borderaxespad=0.3)

def fig3b(ax, B):
    runs = B['runs']
    keys = [('FCI 1e+07 shots', 'FCI,\n$10^7$ shots', C[0]), ('CCSD(T)', 'CCSD(T)', C[4]), ('CCSD', 'CCSD', C[5]),
            ('depolarized p=0.001, 1e7 shots', 'depol.\n$p=10^{-3}$', C[7]), ('depolarized p=0.01, 1e7 shots', 'depol.\n$p=10^{-2}$', C[8])]
    x = np.arange(len(keys)); w = 0.38
    mx = [np.mean([r['max_E'] for r in runs if r['source'] == k and r['N'] == 400]) for k, _, _ in keys]
    fF = [np.mean([r['rmse_F'] for r in runs if r['source'] == k and r['N'] == 400]) for k, _, _ in keys]
    cols = [c for *_, c in keys]
    ax.bar(x - w / 2, mx, w, color=cols, label='max |energy error| (mE$_h$)')
    ax.bar(x + w / 2, fF, w, color=cols, alpha=0.45, hatch='///', edgecolor=cols, label='force RMSE (mE$_h$/Å)')
    ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in keys], fontsize=7.5)
    ax.axhline(EPS, c='k', lw=0.7, ls=':'); ax.set_ylabel('Error at $N$ = 400'); ax.set_ylim(0, max(mx) * 1.35)
    ax.legend(fontsize=8, loc='upper left')

def fig4(axs, V, costs):
    ax = axs[0]; cv = V['curves']['sym']; r = np.array(cv['r']); E0 = min(cv['FCI'])
    ax.plot(r, (np.array(cv['FCI']) - E0) * 1e3, 'k-', lw=1.6, label='FCI (exact)')
    ax.plot(r, (np.array(cv['CCSDT']) - E0) * 1e3, '--', c=C[4], lw=1.2, label='CCSD(T)')
    sel = [m for m in V['models'] if m['M'] != 'exact']
    for i, m in enumerate(sel[:3]):
        ax.plot(r, (np.array(m['curves']['sym']) - E0) * 1e3, ':', c=C[1], lw=1.3, label='GP from shots' if i == 0 else None)
    ax.set_xlabel('Symmetric O–H stretch, $r$ (Å)'); ax.set_ylabel('$E - E_{\\min}$ (mE$_h$)'); ax.legend(fontsize=8, loc='lower right')
    ins = ax.inset_axes([0.23, 0.56, 0.36, 0.37])
    ins.plot(r, (np.array(cv['CCSDT']) - np.array(cv['FCI'])) * 1e3, '--', c=C[4], lw=1.2)
    for m in sel[:3]: ins.plot(r, (np.array(m['curves']['sym']) - np.array(cv['FCI'])) * 1e3, ':', c=C[1], lw=1.3)
    ins.axhline(0, c='k', lw=0.6); ins.set_ylabel('Error (mE$_h$)', fontsize=8); ins.tick_params(labelsize=7.5)
    ax = axs[1]; labs = list(costs.keys()); vals = [costs[k] for k in labs]
    ax.barh(range(len(labs)), vals, color=[C[8], C[5], C[0]][:len(labs)], height=0.6); ax.set_xscale('log')
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=8)
    for i, v in enumerate(vals):
        e = int(np.floor(np.log10(v))); ax.text(v * 1.3, i, r'%.1f$\times10^{%d}$' % (v / 10 ** e, e), va='center', fontsize=8)
    ax.set_xlabel('Total shots to a 1 kcal/mol/Å potential'); ax.set_xlim(min(vals) / 3, max(vals) * 40)
