
import numpy as np, json
from collections import defaultdict
EPS = 1.6
def law(R, s1, nmin=100):
    agg = defaultdict(list)
    for r in R: agg[(r['N'], str(r['M']))].append(r)
    tab = []
    for (N, M), rs in sorted(agg.items(), key=lambda x: (x[0][0], float(x[0][1]) if x[0][1] != 'exact' else 1e99)):
        row = dict(N=N, M=M, n=len(rs), rel_E=float(np.mean([x['rel_E'] for x in rs])), rel_E_sd=float(np.std([x['rel_E'] for x in rs])),
                   rmse_F=float(np.mean([x['rmse_F'] for x in rs])), max_E=float(np.mean([x['max_E'] for x in rs])))
        if M != 'exact':
            row['T'] = float(N*np.mean([x['shots_per_geom'] for x in rs])); row['kappa'] = float((row['rel_E']*1e-3)**2*row['T']/s1**2)
        tab.append(row)
    ex = {r['N']: r['rel_E'] for r in tab if r['M'] == 'exact'}; exF = {r['N']: r['rmse_F'] for r in tab if r['M'] == 'exact'}
    for r in tab:
        if r['M'] != 'exact': r['noise_dominated'] = bool(r['rel_E'] > 3*ex[r['N']])
    kap = [r['kappa'] for r in tab if r['M'] != 'exact' and r['noise_dominated'] and r['N'] >= nmin]
    def tstar(key):
        TS = {}
        for N in sorted(ex):
            pts = sorted([(r['T'], r[key]) for r in tab if r['N'] == N and r['M'] != 'exact'])
            if pts and pts[0][1] <= EPS: TS[N] = ('<=', float(pts[0][0])); continue
            for (t1, e1), (t2, e2) in zip(pts, pts[1:]):
                if e1 > EPS >= e2:
                    TS[N] = ('=', float(np.exp(np.log(t1)+(np.log(EPS)-np.log(e1))*(np.log(t2)-np.log(t1))/(np.log(e2)-np.log(e1))))); break
        return TS
    nd = [r for r in tab if r['M'] != 'exact' and r['noise_dominated'] and r['N'] >= nmin]
    slope = float(np.polyfit(np.log([r['T'] for r in nd]), np.log([r['rel_E'] for r in nd]), 1)[0]) if len(nd) > 3 else None
    ndF = [r for r in tab if r['M'] != 'exact' and r['rmse_F'] > 3*exF[r['N']] and r['N'] >= nmin]
    slopeF = float(np.polyfit(np.log([r['T'] for r in ndF]), np.log([r['rmse_F'] for r in ndF]), 1)[0]) if len(ndF) > 3 else None
    return dict(table=tab, kappa_median=float(np.median(kap)) if kap else None, kappa_iqr=[float(np.percentile(kap, 25)), float(np.percentile(kap, 75))] if kap else None, n_kappa=len(kap),
                Tstar_E=tstar('rel_E'), Tstar_F=tstar('rmse_F'), slope_E=slope, slope_F=slopeF, exact_E=ex, exact_F=exF, sigma1=s1, M_ca=(s1/(EPS*1e-3))**2)
