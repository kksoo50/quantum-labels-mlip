"""E1: label-noise statistics of the emulated device (unbiasedness, Gaussianity, per-shot spread, cost of forces)."""
import json,numpy as np
from common import *
P=load_pool(); out={}
sd1=np.sqrt(np.einsum('nii->ni',P['percov']))                # per-shot sd: E, dE/dr1, dE/dr2, dE/dtheta
out['per_shot_sd_mean']=sd1.mean(0).tolist(); out['per_shot_sd_range_E']=[float(sd1[:,0].min()),float(sd1[:,0].max())]
corr=P['percov'][:,0,1:]/(sd1[:,:1]*sd1[:,1:]); out['corr_E_grad_mean']=corr.mean(0).tolist()
lev={}
for M in LEVELS:
    s=P['est'][M]; dE=s['E']-P['E']; dG=s['G']-P['G']
    sdp=np.sqrt(s['cov'][:,0,0]); zE=dE/sdp; zG=dG/np.sqrt(np.einsum('nii->ni',s['cov'])[:,1:])
    sd_exact=np.sqrt(P['percov'][:,0,0]/s['shots'])
    lev[f'{M:.0e}']=dict(shots_mean=float(s['shots'].mean()),rms_dE_mEh=float(np.sqrt(np.mean(dE**2))*1e3),mean_dE_mEh=float(dE.mean()*1e3),
        sem_mean_dE_mEh=float(dE.std()/np.sqrt(len(dE))*1e3),rms_dG_mEh=np.sqrt(np.mean(dG**2,0)).dot(1e3).tolist(),
        z_E_mean=float(zE.mean()),z_E_sd=float(zE.std()),z_G_sd=zG.std(0).tolist(),frac_absz_gt3=float(np.mean(np.abs(zE)>3)),
        pred_sd_E_mEh=float(np.sqrt(np.mean(sd_exact**2))*1e3))
out['levels']=lev
# finite-difference forces at the same total shots: 1 + 2*3 energy evaluations, step h
sE=sd1[:,0].mean(); sg=sd1[:,1:].mean(0)
for h in (0.005,0.01,0.02):
    sd_fd=np.sqrt(2)*sE/(2*h)                                  # per-shot-equivalent sd of a central difference (each energy gets M shots)
    out[f'fd_h{h}']=dict(sd_per_shot=float(sd_fd),noise_ratio_vs_shared=float(sd_fd/sg[0]),shot_ratio_same_precision=float(7*(sd_fd/sg[0])**2))
out['chem_acc_single_point_shots']=float((sE/1.6e-3)**2)
json.dump(out,open('results/noise.json','w'),indent=1); print(json.dumps(out,indent=1))
