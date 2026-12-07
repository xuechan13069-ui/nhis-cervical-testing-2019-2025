"""Compare Python and R outputs with explicit numerical tolerances; assemble
Phase 6 results without copying respondent-level data or runtime binaries."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from scipy import stats
from phase6_inference import Design,SPECS,OUT,pooled_rows
from revision_analysis import G1,G2,THREE,scalar_pool

ROOT=Path(__file__).resolve().parent
DEST=ROOT.parent/'outputs'/'Phase6'; RES=DEST/'results'; SCRIPTS=DEST/'scripts'
RES.mkdir(parents=True,exist_ok=True); SCRIPTS.mkdir(exist_ok=True)
base=pd.read_csv(OUT/'compact_public_data.csv',low_memory=False)
extra=OUT/'extra'
has_extra=(extra/'r_contrasts_pooled.csv').exists()
all_specs=SPECS+([('G1_broad_same_type_domain',G1,'underscreened',THREE),('G2_exclude_2023',G2,'recent_test',THREE)] if has_extra else [])
def read_result(name):
    a=pd.read_csv(OUT/name)
    if has_extra and (extra/name).exists(): a=pd.concat([a,pd.read_csv(extra/name)],ignore_index=True)
    return a

def pycrude():
    rows=[]
    for label,g,outcome,years in all_specs:
        flag={'G1_broad':'g1','G3_older':'g3','G1_type_aware':'gtype','G2_hyst':'g2','G1_broad_same_type_domain':'gtype','G2_exclude_2023':'g2'}[label]
        for year in years:
            d=base.loc[base.year.eq(year)&base[flag].eq(1)].copy(); y=d[outcome].to_numpy(float); w=d.WTFA_A.to_numpy(float)
            p=np.dot(w,y)/w.sum(); des=Design(base,(year,),False); var=des.covariance(w*(y-p)/w.sum(),des.locate(d))[0,0]
            rows.append(dict(model=label,year=year,n=len(d),estimate=p,se=np.sqrt(var),df=des.df))
    return pd.DataFrame(rows)

checks=[]
def match_file(py,r,keys,fields,label,tol):
    z=py.merge(r,on=keys,suffixes=('_python','_R'),validate='one_to_one'); assert len(z)==len(r), (label,len(z),len(r))
    for col in fields:
        z['absdiff_'+col]=(z[col+'_python']-z[col+'_R']).abs(); mx=z['absdiff_'+col].max()
        checks.append(dict(check=label,metric=col,n=len(z),max_absolute_difference=mx,tolerance=tol,pass_check=mx<=tol))
    return z

crude=match_file(pycrude(),read_result('r_crude.csv'),['model','year'],['n','estimate','se','df'],'annual_crude',1e-10)
crude.to_csv(RES/'R_vs_Python_crude.csv',index=False)
coef=match_file(read_result('coefficients_by_imputation.csv'),read_result('r_coefficients.csv'),['model','family','design','imputation','term'],['beta','se'],'model_coefficients_and_SE',1e-6)
coef.to_csv(RES/'R_vs_Python_coefficients.csv',index=False)
for kind in ['margins','contrasts']:
    keys=['model','family','design','variance','imputation','year']+(['reference'] if kind=='contrasts' else [])
    py=read_result(f'{kind}_by_imputation.csv'); r=read_result(f'r_{kind}.csv'); py['se']=np.sqrt(py.variance_value.clip(lower=0));r['se']=np.sqrt(r.variance_value.clip(lower=0))
    z=match_file(py,r,keys,['estimate','se'],kind+'_by_imputation',1e-6);z.to_csv(RES/f'R_vs_Python_{kind}_imputation.csv',index=False)
    keys=[k for k in keys if k!='imputation']; py=read_result(f'{kind}_pooled.csv'); r=read_result(f'r_{kind}_pooled.csv')
    z=match_file(py,r,keys,['estimate','se'],kind+'_Rubin_pooling',1e-6); z.to_csv(RES/f'R_vs_Python_{kind}_pooled.csv',index=False)
pd.DataFrame(checks).to_csv(RES/'R_validation_summary.csv',index=False)
assert all(c['pass_check'] for c in checks), 'Independent validation tolerance failure'

# Primary estimates and sensitivity comparison: same CIs and Holm family as Phase 4.
a=read_result('contrasts_pooled.csv'); b=pd.read_csv(OUT/'bootstrap_pooled.csv'); z=pd.concat([a,b],ignore_index=True)
primary=z[(z.family=='logistic')&(z.design=='public')&(z.variance=='full')].copy()
primary.to_csv(RES/'preferred_logistic_full_contrasts.csv',index=False)
# Sensitivity to finite survey df and Rubin/Barnard-Rubin degrees of freedom.
im=read_result('contrasts_by_imputation.csv'); im=im[(im.family=='logistic')&(im.design=='public')&(im.variance=='full')]
dfmap={label:Design(base,yrs,False).df for label,_,_,yrs in all_specs}; tr=[]
for (model,yr,ref),g in im.groupby(['model','year','reference'],sort=False):
    q,total=scalar_pool(g.estimate,g.variance_value); m=len(g); between=np.var(g.estimate,ddof=1); lam=(1+1/m)*between/total
    old=(m-1)/lam**2 if lam>0 else np.inf; complete=dfmap[model]; obs=(complete+1)/(complete+3)*complete*(1-lam); df=1/(1/old+1/obs)
    se=np.sqrt(total); t=stats.t.ppf(.975,df);tr.append(dict(model=model,year=yr,reference=ref,estimate=q,se=se,df_complete=complete,df_barnard_rubin=df,lcl=q-t*se,ucl=q+t*se,p=2*stats.t.sf(abs(q/se),df)))
t=pd.DataFrame(tr);t['p_holm']=np.nan
from revision_analysis import holm_adjust
for _,g in t.groupby('model'):t.loc[g.index,'p_holm']=holm_adjust(g.p)
t.to_csv(RES/'finite_df_sensitivity.csv',index=False)
m=read_result('margins_pooled.csv');m[(m.family=='logistic')&(m.design=='public')&(m.variance=='full')].to_csv(RES/'preferred_logistic_full_margins.csv',index=False)
basecomp=z.merge(primary[['model','year','reference','estimate','se']],on=['model','year','reference'],suffixes=('','_preferred'),validate='many_to_one');basecomp['se_ratio_to_preferred']=basecomp.se/basecomp.se_preferred;basecomp['difference_from_preferred']=basecomp.estimate-basecomp.estimate_preferred
basecomp.to_csv(RES/'all_contrast_sensitivities.csv',index=False)
pred=read_result('prediction_diagnostics.csv'); assert (pred.loc[pred.family=='logistic','n_outside']==0).all(); pred.to_csv(RES/'prediction_diagnostics.csv',index=False)
boot=pd.read_csv(OUT/'bootstrap_by_imputation.csv'); assert (boot.replicates+boot.failed==250).all()
boot[['model','imputation','replicates','failed']].drop_duplicates().to_csv(RES/'bootstrap_convergence.csv',index=False)
for fn in ['margins_by_imputation.csv','contrasts_by_imputation.csv','coefficients_by_imputation.csv','bootstrap_by_imputation.csv','bootstrap_pooled.csv','r_crude.csv','r_coefficients.csv','r_margins.csv','r_contrasts.csv','r_margins_pooled.csv','r_contrasts_pooled.csv','margins_pooled.csv','contrasts_pooled.csv']:
    read_result(fn).to_csv(RES/fn,index=False)
co=read_result('coefficients_by_imputation.csv'); co=co[co.family.eq('poisson')]; prs=[]
for (model,design,term),df in co.groupby(['model','design','term'],sort=False):
    q,v=scalar_pool(df.beta,df.se**2); se=np.sqrt(v);prs.append(dict(model=model,design=design,term=term,aPR=np.exp(q),lcl=np.exp(q-1.96*se),ucl=np.exp(q+1.96*se),p=2*stats.norm.sf(abs(q/se)),imputations=len(df)))
pd.DataFrame(prs).to_csv(RES/'modified_poisson_aPR_pooled.csv',index=False)
for fn in ['analysis_phase1.py','adjusted_models.py','revision_analysis.py','phase2_analysis.py','type_aware_refinement.py','phase6_inference.py','phase6_extra.py','phase6_independent_survey.R','phase6_mi_pool.R','phase6_finalize.py']:
    shutil.copy2(ROOT/fn,SCRIPTS/fn)
print(pd.DataFrame(checks).to_string(index=False));print('PASS: R/Python comparisons, bounded predictions, bootstrap and pooling; tables:',len(list(RES.glob('*.csv'))))
