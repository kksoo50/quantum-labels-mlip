import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from collections import defaultdict
plt.rcParams.update({'font.size':11,'axes.labelsize':12,'axes.titlesize':12,'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'savefig.bbox':'tight'})
NAVY,ORA,GRN,GRY='#1f4e79','#d55e00','#009e73','0.4'
# ---------------- Figure S5: H2
R=json.load(open('/home/claude/h2/grid_est_cart.json')); L=json.load(open('/home/claude/h2/law_est.json')); s1=L['sigma1']
def agg(grad):
    a=defaultdict(list)
    for r in R:
        if r['grad']==grad and r['M']!='exact' and r['N']>=20: a[(r['N'],r['M'])].append(r)
    return [dict(N=N,M=M,T=N*np.mean([x['spg'] for x in v]),E=np.mean([x['rel_E'] for x in v]),F=np.mean([x['rmse_Fcart'] for x in v])) for (N,M),v in a.items()]
EF=agg(True); EO=agg(False)
fig,ax=plt.subplots(1,2,figsize=(10,4.0))
mk={20:'o',40:'s',80:'^',160:'D'}
for rows,col,lab in ((EF,NAVY,'energy + gradient labels'),(EO,ORA,'energy labels only')):
    for N in (20,40,80,160):
        rr=sorted([r for r in rows if r['N']==N],key=lambda r:r['T'])
        ax[0].loglog([r['T'] for r in rr],[r['E'] for r in rr],marker=mk[N],ls='none',ms=6,mfc='none' if col==NAVY else col,mec=col,mew=1.2)
        ax[1].loglog([r['T'] for r in rr],[r['F'] for r in rr],marker=mk[N],ls='none',ms=6,mfc='none' if col==NAVY else col,mec=col,mew=1.2)
Tl=np.logspace(4,8.3,20)
for k,col in ((L['EF']['kappa'],NAVY),(L['E']['kappa'],ORA)): ax[0].loglog(Tl,np.sqrt(k*s1**2/Tl)*1e3,c=col,lw=1.2)
for a in ax: a.axhline(1.594,c=GRY,ls=':',lw=1); a.set_xlabel('Total shots, $T = NM$')
ax[0].text(3e7,1.8,'1 kcal/mol',color=GRY,fontsize=10); ax[0].set_ylabel('Relative-energy RMSE (mE$_h$)'); ax[1].set_ylabel('Force RMSE (mE$_h$/Å)')
ax[0].set_title('Relative energies',loc='left'); ax[1].set_title('Forces',loc='left')
for a,l in zip(ax,'ab'): a.text(-0.16,1.04,l,transform=a.transAxes,fontsize=15,fontweight='bold')
from matplotlib.lines import Line2D
h=[Line2D([],[],marker='o',ls='none',mfc='none',mec=NAVY,mew=1.2,label='energy + gradient labels'),Line2D([],[],marker='o',ls='none',mfc=ORA,mec=ORA,label='energy labels only')]+[Line2D([],[],marker=mk[N],ls='none',mfc='none',mec='k',label=f'N = {N}') for N in (20,40,80,160)]
fig.legend(handles=h,loc='upper center',ncol=6,frameon=False,bbox_to_anchor=(0.5,-0.02),fontsize=9.5)
fig.savefig('figs/FigureS5.png'); plt.close(fig)
# ---------------- Figure S6: sigma1 vs lambda
S=[]
for f in ('/home/claude/nh3/results/scal_small.json','/home/claude/nh3/results/scal_big.json','/home/claude/nh3/results/scal_chain.json','/home/claude/nh3/results/scal_chain2.json','/home/claude/nh3/results/scal_chain3.json'):
    S+=json.load(open(f))
D={}
for r in S:
    if r['mol']=='H2chain': continue
    if r['mol'] in ('H6chain','H10chain') and not (r.get('sigma1')==r.get('sigma1')): continue
    D[r['mol']]=r
json.dump(D,open('scaling_all.json','w'),indent=1)
ex=[r for r in D.values() if 'sigma1' in r]; lam=[r for r in D.values()]
fig,ax=plt.subplots(1,2,figsize=(10,4.0))
mol=[r for r in ex if 'chain' not in r['mol']]; ch=[r for r in ex if 'chain' in r['mol']]
ax[0].loglog([r['lam'] for r in mol],[r['sigma1'] for r in mol],'o',c=NAVY,ms=7,label='molecules')
ax[0].loglog([r['lam'] for r in ch],[r['sigma1'] for r in ch],'s',mfc='none',mec=GRN,mew=1.5,ms=7,label='hydrogen chains')
for r in mol:
    if r['mol'] in ('H2','LiH','N2'):
        nm={'H2':'H$_2$','LiH':'LiH','N2':'N$_2$'}[r['mol']]; ax[0].text(r['lam']*1.15,r['sigma1']*0.8,nm,fontsize=9)
ax[0].annotate('HF, H$_2$O,\nNH$_3$, CH$_4$',xy=(62,21),xytext=(14,60),fontsize=9,arrowprops=dict(arrowstyle='-',color='0.5',lw=0.8))
xx=np.logspace(0,2.3,10)
for fac,ls in ((1,'-'),(0.4,'--'),(0.2,':')): ax[0].loglog(xx,fac*xx,c=GRY,ls=ls,lw=1)
ax[0].text(150,150,'λ',color=GRY,fontsize=9,va='center'); ax[0].text(150,60,'0.4λ',color=GRY,fontsize=9,va='center'); ax[0].text(150,30,'0.2λ',color=GRY,fontsize=9,va='center')
ax[0].set_xlabel('Pauli one-norm λ (E$_h$)'); ax[0].set_ylabel('Single-shot spread σ$_1$ (E$_h$)'); ax[0].legend(frameon=False,loc='lower right'); ax[0].set_title('σ$_1$ follows the one-norm',loc='left'); ax[0].set_xlim(1,260)
ax[0].set_ylim(0.2,200)
chl=sorted([r for r in lam if 'chain' in r['mol']],key=lambda r:r['qubits']); mo=sorted([r for r in lam if 'chain' not in r['mol']],key=lambda r:r['qubits'])
a2=ax[1]; a2.semilogy([r['qubits'] for r in chl],[r['lam'] for r in chl],'s-',mfc='none',mec=GRN,c=GRN,mew=1.5,ms=7,label='λ, hydrogen chains')
a2.semilogy([r['qubits'] for r in mo],[r['lam'] for r in mo],'o',c=NAVY,ms=7,label='λ, molecules')
a2.semilogy([r['qubits'] for r in chl],[r['settings'] for r in chl],'s--',mfc='none',mec=ORA,c=ORA,mew=1.5,ms=7,label='QWC settings, chains')
a2.semilogy([r['qubits'] for r in mo],[r['settings'] for r in mo],'o',mfc=ORA,mec=ORA,ms=7,label='QWC settings, molecules')
for r in mo:
    if r['mol'] in ('C2H4','C2H6'): a2.text(r['qubits']-4.2,r['settings']*1.15,{'C2H4':'C$_2$H$_4$','C2H6':'C$_2$H$_6$'}[r['mol']],fontsize=9)
a2.set_xlabel('Qubits'); a2.set_ylabel('λ (E$_h$)  or  number of settings'); a2.set_title('λ grows slowly; settings grow fast',loc='left'); a2.legend(frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(0.5,-0.18),ncol=2)
for a,l in zip(ax,'ab'): a.text(-0.16,1.04,l,transform=a.transAxes,fontsize=15,fontweight='bold')
fig.savefig('figs/FigureS6.png'); plt.close(fig)
for r in sorted(D.values(),key=lambda r:(('chain' in r['mol']),r['qubits'])): print(r['mol'],r['qubits'],r['nP'],r['settings'],round(r['lam'],2),round(r.get('sigma1',float('nan')),3),round(r.get('ratio',float('nan')),3))
