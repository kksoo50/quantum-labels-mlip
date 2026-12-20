"""E3: cost law. RMSE^2 ~ kappa*sigma1^2/T in the noise-dominated regime; T* for chemical accuracy."""
import json,numpy as np
from collections import defaultdict
EPS=1.6   # mEh, 1 kcal/mol
noise=json.load(open('results/noise.json')); s1=noise['per_shot_sd_mean'][0]      # Eh per shot (energy)
out={'sigma1_E_Eh':s1,'M_ca':(s1/(EPS*1e-3))**2}
for tag in ('EF','E'):
    R=json.load(open(f'results/grid_{tag}.json')); agg=defaultdict(list)
    for r in R: agg[(r['N'],str(r['M']))].append(r)
    tab=[]
    for (N,M),rs in sorted(agg.items(),key=lambda x:(x[0][0],float(x[0][1]) if x[0][1]!='exact' else 1e99)):
        rel=np.mean([x['rel_E'] for x in rs]); F=np.mean([x['rmse_F'] for x in rs])
        row=dict(N=N,M=M,rel_E=float(rel),rel_E_sd=float(np.std([x['rel_E'] for x in rs])),rmse_F=float(F),max_E=float(np.mean([x['max_E'] for x in rs])))
        if M!='exact':
            spg=np.mean([x['shots_per_geom'] for x in rs]); row['T']=float(N*spg); row['kappa']=float((rel*1e-3)**2*row['T']/s1**2)
            row['noise_model']=float(np.mean([x['noise_rmse_model'] for x in rs]))
        tab.append(row)
    ex={r['N']:r['rel_E'] for r in tab if r['M']=='exact'}; exF={r['N']:r['rmse_F'] for r in tab if r['M']=='exact'}
    for r in tab:
        if r['M']!='exact': r['noise_dominated']=bool(r['rel_E']>3*ex[r['N']])
    kap=[r['kappa'] for r in tab if r['M']!='exact' and r['noise_dominated'] and r['N']>=100]
    # T* per N by log-log interpolation
    def tstar(key):
        TS={}
        for N in sorted(ex):
            pts=sorted([(r['T'],r[key]) for r in tab if r['N']==N and r['M']!='exact'])
            if pts and pts[0][1]<=EPS: TS[N]=float(pts[0][0]); continue      # already below at lowest budget (upper bound)
            for (t1,e1),(t2,e2) in zip(pts,pts[1:]):
                if e1>EPS>=e2:
                    TS[N]=float(np.exp(np.log(t1)+(np.log(EPS)-np.log(e1))*(np.log(t2)-np.log(t1))/(np.log(e2)-np.log(e1)))); break
        return TS
    Tstar=tstar('rel_E'); TstarF=tstar('rmse_F')
    # log-log slope of error vs T in the noise-dominated regime
    nd=[r for r in tab if r['M']!='exact' and r['noise_dominated']]
    slope=float(np.polyfit(np.log([r['T'] for r in nd]),np.log([r['rel_E'] for r in nd]),1)[0]) if len(nd)>3 else None
    ndF=[r for r in tab if r['M']!='exact' and r['rmse_F']>3*exF[r['N']]]
    slopeF=float(np.polyfit(np.log([r['T'] for r in ndF]),np.log([r['rmse_F'] for r in ndF]),1)[0]) if len(ndF)>3 else None
    out[tag]=dict(table=tab,kappa_median=float(np.median(kap)) if kap else None,kappa_iqr=[float(np.percentile(kap,25)),float(np.percentile(kap,75))] if kap else None,
                  Tstar_by_N=Tstar,Tstar_min=float(min(Tstar.values())) if Tstar else None,TstarF_by_N=TstarF,TstarF_min=float(min(TstarF.values())) if TstarF else None,exact_rel_E_by_N=ex,exact_F_by_N=exF,slope_E=slope,slope_F=slopeF)
json.dump(out,open('results/law.json','w'),indent=1)
for tag in ('EF','E'):
    o=out[tag]; print(tag,'kappa',o['kappa_median'],o['kappa_iqr'],'slopes',o['slope_E'],o['slope_F']); print('  T*E',{k:'%.2e'%v for k,v in o['Tstar_by_N'].items()}); print('  T*F',{k:'%.2e'%v for k,v in o['TstarF_by_N'].items()}); print('  exactE',{k:round(v,3) for k,v in o['exact_rel_E_by_N'].items()},'exactF',{k:round(v,2) for k,v in o['exact_F_by_N'].items()})
print('M_ca %.3e'%out['M_ca'])
