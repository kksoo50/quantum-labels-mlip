import json,numpy as np,pickle
from collections import defaultdict
EPS=1.594   # mEh = 1 kcal/mol ; forces: 1 kcal/mol/A = 1.594 mEh/A
D=pickle.load(open('data.pkl','rb')); P=D['pool']
s1=float(np.sqrt(np.mean([p['percov'][0,0] for p in P]))); s1g=float(np.sqrt(np.mean([p['percov'][1,1] for p in P])))
out=dict(sigma1=s1,sigma1_grad=s1g,M_ca=(s1/(EPS*1e-3))**2)
import sys
R=json.load(open(sys.argv[1])); LOUT=sys.argv[2]
for tag,gflag in (('EF',True),('E',False)):
    agg=defaultdict(list)
    for r in R:
        if r['grad']==gflag: agg[(r['N'],str(r['M']))].append(r)
    tab=[]
    for (N,M),rs in agg.items():
        row=dict(N=N,M=M,rel_E=float(np.mean([x['rel_E'] for x in rs])),rmse_F=float(np.mean([x['rmse_F'] for x in rs])),max_E=float(np.mean([x['max_E'] for x in rs])),ell=float(np.median([x['ell'] for x in rs])))
        if M!='exact':
            row['T']=float(N*np.mean([x['spg'] for x in rs])); row['kappa']=float((row['rel_E']*1e-3)**2*row['T']/s1**2)
            row['kappaF']=float((row['rmse_F']*1e-3)**2*row['T']/s1**2); row['noise_model']=float(np.mean([x['noise_model'] for x in rs]))
        tab.append(row)
    tab.sort(key=lambda r:(r['N'],float(r['M']) if r['M']!='exact' else 1e99))
    ex={r['N']:r['rel_E'] for r in tab if r['M']=='exact'}; exF={r['N']:r['rmse_F'] for r in tab if r['M']=='exact'}
    for r in tab:
        if r['M']!='exact': r['nd']=bool(r['rel_E']>3*ex[r['N']]); r['ndF']=bool(r['rmse_F']>3*exF[r['N']])
    def tstar(key):
        TS={}
        for N in sorted(ex):
            pts=sorted([(r['T'],r[key]) for r in tab if r['N']==N and r['M']!='exact'])
            if pts[0][1]<=EPS: TS[N]=('<=',pts[0][0]); continue
            for (t1,e1),(t2,e2) in zip(pts,pts[1:]):
                if e1>EPS>=e2: TS[N]=('=',float(np.exp(np.log(t1)+(np.log(EPS)-np.log(e1))*(np.log(t2)-np.log(t1))/(np.log(e2)-np.log(e1))))); break
        return TS
    nd=[r for r in tab if r['M']!='exact' and r['nd'] and r['N']>=20]
    ndF=[r for r in tab if r['M']!='exact' and r['ndF'] and r['N']>=20]
    o=dict(table=tab,exact_E=ex,exact_F=exF,Tstar=tstar('rel_E'),TstarF=tstar('rmse_F'),
           kappa=float(np.median([r['kappa'] for r in nd])) if nd else None,kappa_rng=[float(min(r['kappa'] for r in nd)),float(max(r['kappa'] for r in nd))] if nd else None,
           kappaF=float(np.median([r['kappaF'] for r in ndF])) if ndF else None,
           slope=float(np.polyfit(np.log([r['T'] for r in nd]),np.log([r['rel_E'] for r in nd]),1)[0]) if len(nd)>3 else None,
           slopeF=float(np.polyfit(np.log([r['T'] for r in ndF]),np.log([r['rmse_F'] for r in ndF]),1)[0]) if len(ndF)>3 else None)
    out[tag]=o
json.dump(out,open(LOUT,'w'),indent=1)
print('sigma1 %.4f grad %.4f  M_ca %.3e'%(s1,s1g,out['M_ca']))
for tag in ('EF','E'):
    o=out[tag]; print(tag,'kappa',o['kappa'],o['kappa_rng'],'kF',o['kappaF'],'slopes',o['slope'],o['slopeF'])
    print(' exactE',{k:round(v,3) for k,v in o['exact_E'].items()}); print(' exactF',{k:round(v,3) for k,v in o['exact_F'].items()})
    print(' T*E',o['Tstar']); print(' T*F',o['TstarF'])
    for r in o['table']:
        if r['N'] in (20,80,160): print('  ',r['N'],r['M'],round(r['rel_E'],3),round(r['rmse_F'],3),r.get('T'),round(r.get('kappa',0),3),r.get('nd'),round(r.get('noise_model',0),3),round(r['ell'],3))
