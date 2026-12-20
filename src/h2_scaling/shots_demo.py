import numpy as np, json, h2engine as h, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'savefig.bbox':'tight'})
e=h.H2Engine(); P=h.PAULIS; R=0.74
c,dc=h.coeffs(R); E,psi,gap,_=h.ground(c); ev=h.expvals(psi); coef=np.vstack([c,dc])
f=np.array([np.abs(c[g]).sum() for g in e.groups]); f/=f.sum()
probs=[];OE=[];OG=[]
for gi,g in enumerate(e.groups):
    p=np.abs(e.U[gi]@psi)**2; p/=p.sum(); O=coef[:,g]@np.array([e.sgn[k] for k in g]); probs.append(p); OE.append(O[0]); OG.append(O[1])
out=dict(E=E,dE=float(dc@ev))
# setting 1: ten real shots
rng=np.random.default_rng(2026)
ten=rng.choice(16,10,p=probs[0]); out['ten']=[format(b,'04b') for b in ten]
out['ten_OE']=[float(OE[0][b]) for b in ten]; out['ten_mean']=float(np.mean(out['ten_OE']))
out['set1_exact']=float(OE[0]@probs[0]); out['set1_sd']=float(np.sqrt(OE[0]**2@probs[0]-(OE[0]@probs[0])**2))
# setting 2 details: amplitudes before and after rotation
U=e.U[1]; out['set2_ops']=''.join(e.gops[1][j] for j in range(4))
phi=U@psi; out['set2_probs']={format(b,'04b'):float(abs(phi[b])**2) for b in range(16) if abs(phi[b])**2>1e-9}
out['set2_OE']={format(b,'04b'):float(OE[1][b]) for b in range(16) if probs[1][b]>1e-9}
out['set2_OG']={format(b,'04b'):float(OG[1][b]) for b in range(16) if probs[1][b]>1e-9}
out['set2_strings']=[h.plabel(P[k]) for k in e.groups[1]]
out['set2_vals']={h.plabel(P[k]):{format(b,'04b'):int(e.sgn[k][b]) for b in range(16) if probs[1][b]>1e-9} for k in e.groups[1]}
out['f']=f.tolist()
# full experiment repeated: estimate E with M shots total
def experiment(M,rng):
    n=np.maximum(1,np.floor(M*f+rng.random(len(f))).astype(int)); est=c[0]; estg=dc[0]
    for gi in range(len(f)):
        cnt=rng.multinomial(n[gi],probs[gi]); est+=OE[gi]@cnt/n[gi]; estg+=OG[gi]@cnt/n[gi]
    return est,estg
s1=np.sqrt(sum(((OE[g]**2@probs[g])-(OE[g]@probs[g])**2)/f[g] for g in range(len(f))))
s1g=np.sqrt(sum(((OG[g]**2@probs[g])-(OG[g]@probs[g])**2)/f[g] for g in range(len(f))))
out['sigma1_074']=float(s1); out['sigma1g_074']=float(s1g)
rep={}
rng=np.random.default_rng(7)
for M in (100,1000,10000,100000):
    X=np.array([experiment(M,rng) for _ in range(2000)])
    rep[M]=dict(meanE=float(X[:,0].mean()),sdE=float(X[:,0].std()),predE=float(s1/np.sqrt(M)),meanG=float(X[:,1].mean()),sdG=float(X[:,1].std()),predG=float(s1g/np.sqrt(M)),
               frac_within_1sd=float(np.mean(abs(X[:,0]-E)<s1/np.sqrt(M))),frac_chem=float(np.mean(abs(X[:,0]-E)<1.594e-3)))
    if M==1000: hist=X[:,0].copy()
out['repeat']=rep; print(json.dumps(rep,indent=1)); print(out['ten'],out['ten_mean'],out['set1_exact'],out['set1_sd'],s1,s1g)
print(out['set2_ops'],out['set2_probs'],out['set2_OE'],out['set2_strings'])
json.dump(out,open('shots_demo.json','w'),indent=1)
# Figure H0
fig,ax=plt.subplots(1,2,figsize=(6.5,2.6)); fig.subplots_adjust(wspace=0.38)
rng=np.random.default_rng(11); nmax=20000; nn=np.arange(1,nmax+1)
for k,col in enumerate(('#c0504d','#1f4e79','#9bbb59')):
    sh=rng.choice(16,nmax,p=probs[0]); run=np.cumsum(OE[0][sh])/nn
    ax[0].semilogx(nn,run,c=col,lw=0.9,label=f'run {k+1}')
ex=out['set1_exact']; sd=out['set1_sd']
ax[0].fill_between(nn,ex-sd/np.sqrt(nn),ex+sd/np.sqrt(nn),color='0.85',lw=0,label='exact ± s/√n')
ax[0].axhline(ex,c='k',lw=0.8); ax[0].set_ylim(ex-0.25,ex+0.25)
ax[0].set_xlabel('number of shots n (setting 1)'); ax[0].set_ylabel('running average (E$_h$)'); ax[0].set_title('a  Averaging the shots of one setting',loc='left',fontsize=9); ax[0].legend(frameon=False,fontsize=7,loc='lower right')
xx=np.linspace(hist.min(),hist.max(),200)
ax[1].hist((hist-E)*1e3,bins=40,density=True,color='#4bacc6',alpha=0.8,label='2000 repeated experiments')
s=rep[1000]['predE']*1e3; g=np.linspace(-4*s,4*s,200); ax[1].plot(g,np.exp(-0.5*(g/s)**2)/(s*np.sqrt(2*np.pi)),'k',lw=1,label='Gaussian, s.d. σ$_1$/√M')
ax[1].set_xlabel('energy estimate − exact (mE$_h$)'); ax[1].set_ylabel('probability density'); ax[1].set_title('b  Full energy, M = 1000 shots',loc='left',fontsize=9); ax[1].legend(frameon=False,fontsize=7,loc='upper left',bbox_to_anchor=(0.0,1.0)); ax[1].set_xlim(-48,62); ax[1].set_ylim(0,0.05)
fig.savefig('figs/H0_shots.png'); plt.close(fig)
