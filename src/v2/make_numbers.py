import json
W=json.load(open('results/v2/water_law_v2.json')); A=json.load(open('results/v2/nh3_law.json'))
S=json.load(open('results/v2/water_schemes_summary.json')); H=json.load(open('results/v2/nh3_summary.json'))
Sh=json.load(open('results/v2/water_shadows.json'))
def best(d): return min(v[1] for v in d.values() if v[0]=='=')
N=dict(
 A_s1=H['sd_S0_mean'][0], A_k=A['kappa_median'], A_iqr=A['kappa_iqr'], A_slE=A['slope_E'], A_slF=A['slope_F'],
 A_TE=best(A['Tstar_E']), A_TF=best(A['Tstar_F']), A_Mca=A['M_ca'],
 S2_k=W['S2']['kappa_median'], S2_iqr=W['S2']['kappa_iqr'], S2_TE=best(W['S2']['Tstar_E']), S2_TF=best(W['S2']['Tstar_F']), S2_Mca=W['S2']['M_ca'],
 S0g_k=W['S0_gauss']['kappa_median'], S0g_TE=best(W['S0_gauss']['Tstar_E']), S0g_TF=best(W['S0_gauss']['Tstar_F']), S0g_Mca=W['S0_gauss']['M_ca'],
 A_S2_ratio=(H['sd_S0_mean_first100'][0]/H['sd_S2_mean_first100'][0])**2,
 shadow_ratio_mean_sd=(Sh['shadow_sd_mean'][0]/Sh['qwc_sd_mean_same_geoms'][0])**2, shadow_ratio=Sh['shot_ratio_energy'])
N['A_TEfrac']=N['A_TE']/N['A_Mca']; N['A_TFfrac']=N['A_TF']/N['A_Mca']
N['S2_TEfrac']=N['S2_TE']/N['S2_Mca']; N['S2_TFfrac']=N['S2_TF']/N['S2_Mca']
N['redE_g']=N['S0g_TE']/N['S2_TE']; N['redF_g']=N['S0g_TF']/N['S2_TF']; N['redE_L']=2.9e7/N['S2_TE']; N['redF_L']=2.0e9/N['S2_TF']
N['S0g_TFfrac']=N['S0g_TF']/N['S0g_Mca']; N['S0g_TEfrac']=N['S0g_TE']/N['S0g_Mca']
json.dump(N,open('results/v2/v2_numbers.json','w'),indent=1)
for k,v in N.items(): print(k, v if isinstance(v,list) else f'{v:.4g}')
