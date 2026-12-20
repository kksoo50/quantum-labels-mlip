"""Earlier Figure 1 (kept for reference; not used in the Letter): full-width concept panel (a) above label-noise panels (b) and (c)."""
import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from figures import *
import fig_concept as fc
fc.concept('figs/fig1a_concept.png')
n=json.load(open('results/noise.json'))
fig=plt.figure(figsize=(7,5.0)); gs=fig.add_gridspec(2,2,height_ratios=[1,1.35],hspace=0.32,wspace=0.32,left=0.08,right=0.98,top=0.98,bottom=0.09)
img=plt.imread('figs/fig1a_concept.png'); W=0.955; H=W*7.0*img.shape[0]/img.shape[1]/5.0
ax0=fig.add_axes([0.035,0.995-H,W,H]); ax0.imshow(img); ax0.axis('off')
fig.text(0.015,0.995-0.25*H,'(a)',fontsize=8)
ax1=fig.add_subplot(gs[1,0]); fig1b(ax1); ax1.text(-0.2,1.04,'(b)',transform=ax1.transAxes,fontsize=8)
ax2=fig.add_subplot(gs[1,1]); lv=n['levels']; z=[v['z_E_sd'] for v in lv.values()]; M=[v['shots_mean'] for v in lv.values()]
ax2.semilogx(M,z,'o-',c=C[0],ms=3,label='energy')
for k,mk in ((0,'s'),(2,'^')): ax2.semilogx(M,[v['z_G_sd'][k] for v in lv.values()],mk+'-',c=C[4+k//2],ms=3,label=[r'$\partial E/\partial r_1$','',r'$\partial E/\partial\theta$'][k])
ax2.axhline(1,c='k',lw=0.6,ls=':'); ax2.set_ylim(0.8,1.3); ax2.set_xlabel('Shots per geometry, $M$'); ax2.set_ylabel('s.d. of (error / predicted error)'); ax2.legend(fontsize=6)
ax2.text(-0.2,1.04,'(c)',transform=ax2.transAxes,fontsize=8)
plt.savefig('figs/Figure1_v1_water_panels.png',dpi=300); plt.close()
