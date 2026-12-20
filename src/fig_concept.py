import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
def box(ax,x,y,w,h,txt,fc,fs=8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.04',fc=fc,ec='#333',lw=0.8))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs)
def arrow(ax,x1,y1,x2,y2,txt='',fs=7,dy=0.06):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=10,lw=1,color='#333'))
    if txt: ax.text((x1+x2)/2,(y1+y2)/2+dy,txt,ha='center',va='bottom',fontsize=fs,style='italic')
def concept(fn,w=7.0,h=2.1,fs=8):
    fig,ax=plt.subplots(figsize=(w,h)); ax.set_xlim(0,10); ax.set_ylim(0,3); ax.axis('off')
    box(ax,0.05,1.0,2.15,1.2,'Quantum processor\nprepares $|\\psi(\\mathbf{R})\\rangle$\nfor $N$ geometries','#dbe9f6',fs)
    box(ax,2.7,1.0,2.9,1.2,'One shot record gives\n$\\hat E(\\mathbf{R})$ and every $\\partial\\hat E/\\partial\\mathbf{R}$\nat no extra shots','#fdebd0',fs-0.5)
    box(ax,6.1,1.0,2.05,1.2,'Noise-aware ML\npotential trained on\nnoisy labels','#e5f4e4',fs-0.5)
    box(ax,8.6,1.0,1.3,1.2,'MD,\nspectra,\nbarriers','#efedff',fs)
    arrow(ax,2.2,1.6,2.7,1.6); arrow(ax,5.6,1.6,6.1,1.6); arrow(ax,8.15,1.6,8.6,1.6)
    ax.text(5.0,0.45,'Error of the learned surface: $\\varepsilon\\approx\\sigma_1\\sqrt{\\kappa/T}$ with $T=NM$ total shots.   Systematic label errors set a floor.',ha='center',fontsize=fs-0.5)
    ax.text(5.0,2.6,'The quantum computer sits under the potential (label source), not inside it (regressor).',ha='center',fontsize=fs,weight='bold')
    plt.savefig(fn,dpi=300,bbox_inches='tight'); plt.close()
concept('figs/fig1a_concept.png')
