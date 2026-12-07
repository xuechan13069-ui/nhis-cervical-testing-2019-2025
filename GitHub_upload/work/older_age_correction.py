"""Exclude AGEP_A special codes before age-restricted analysis; repeat older-age
estimates and public-design regression. Also re-estimate official-design
interaction and complete-case/unknown-category checks for all groups.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy import stats
from analysis_phase1 import YEARS,harmonize,domains
from adjusted_models import FORMULA_BASE,pool_rubin,wald_terms
from revision_analysis import G1,G2,G3,full_mean,design_keys,estimate_models,build_imp,independent_fit
from public_design_revision import crude_contrasts

OUT=Path(__file__).resolve().parent/'revision_results'/'age_corrected'
OUT.mkdir(exist_ok=True)

def diagnostics(frames):
    mr=[]; thresholds=[]; reasons=[]; flow=[]
    for year,d in frames.items():
        domain=domains(d)[G3]; r=full_mean(d,domain,'recent_test')
        r.update(year=year,group=G3,age_unknown_excluded_n=int(d.age_invalid_oldg3.sum()))
        mr.append(r)
        common=d.SEX_A.eq(2)&d.known_no_cervical_cancer&d.screening_known&d.hyst.eq(2)
        for age in [66,70,71,75]:
            thresholds.append(dict(year=year,threshold=age,**full_mean(d,common & d.AGEP_A.between(age,85),'recent_test')))
        if year!=2023:
            for o in ['routine_recent','routine_no_followup_recent']:
                reasons.append(dict(year=year,group=G3,outcome=o,**full_mean(d,domain,o)))
        aged=d.SEX_A.eq(2)&d.AGEP_A.between(71,85); can=aged&d.known_no_cervical_cancer; h=can&d.hyst.eq(2)
        flow.append(dict(year=year,female_71plus_known_age_n=int(aged.sum()),cervical_cancer_history_n=int((aged&d.CANEV_A.eq(1)&d.CERVICAN_A.eq(1)).sum()),cervical_cancer_status_unknown_n=int((aged&~d.known_no_cervical_cancer&~(d.CANEV_A.eq(1)&d.CERVICAN_A.eq(1))).sum()),hyst_unknown_n=int((can&~d.hyst.isin([1,2])).sum()),hyst_yes_n=int((can&d.hyst.eq(1)).sum()),screening_unknown_n=int((h&~d.screening_known).sum()),analytic_n=int(domain.sum()),weighted_population=r['weighted_population']))
    for name,rows in [('older_age_crude',mr),('older_thresholds',thresholds),('older_reason_sensitivity',reasons),('older_flow',flow)]: pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)


def public_sensitivity(frames):
    keys=design_keys(frames).assign(year=0).drop_duplicates(); records=[]; interactions=[]
    for g,outcome in [(G1,'underscreened'),(G2,'recent_test'),(G3,'recent_test')]:
        for unknown in [False,True]:
            fits=[]
            for imp in range(1,11):
                d=build_imp(frames,g,imp,unknown)
                b,c,n,_=independent_fit(d,outcome,FORMULA_BASE,keys,True); fits.append((b,c,n))
            b,c,n=pool_rubin(fits)
            for y in [2021,2023,2025]:
                i=n.index(f'C(year, Treatment(2019))[T.{y}]'); se=math.sqrt(c[i,i]); v=b[i]
                records.append(dict(group=g,method='unknown_category' if unknown else 'complete_case',year=y,aPR=math.exp(v),lcl=math.exp(v-1.96*se),ucl=math.exp(v+1.96*se),p=2*stats.norm.sf(abs(v/se))))
        for exposure,term,needle in [('insurance',"C(insurance, Treatment('Insured'))",'T.Uninsured'),('usual_care',"C(usual_care, Treatment('Yes'))",'T.No')]:
            fits=[]
            for imp in range(1,11):
                d=build_imp(frames,g,imp,False)
                b,c,n,_=independent_fit(d,outcome,FORMULA_BASE+f' + C(year, Treatment(2019)):{term}',keys,True); fits.append((b,c,n))
            b,c,n=pool_rubin(fits); stat,df,p=wald_terms(b,c,n,['C(year',f':C({exposure}',needle])
            interactions.append(dict(group=g,exposure=exposure,wald_chi2=stat,df=df,p_interaction=p))
        print('Public-design sensitivities completed',g,flush=True)
    pd.DataFrame(records).to_csv(OUT/'missing_covariate_sensitivity.csv',index=False)
    pd.DataFrame(interactions).to_csv(OUT/'interactions.csv',index=False)

if __name__=='__main__':
    cols=['year','PSTRAT','PPSU','WTFA_A','SEX_A','AGEP_A','HHX','hyst','known_no_cervical_cancer','screening_known','underscreened','recent_test','race_eth','education','insurance','usual_care','poverty_first','routine_recent','routine_no_followup_recent','CANEV_A','CERVICAN_A']
    frames={}
    for y in YEARS:
        d=harmonize(y)[cols].copy(); d['age_invalid_oldg3']=domains(d)[G3]&~d.AGEP_A.between(18,85)
        d['AGEP_A']=d.AGEP_A.where(d.AGEP_A.between(18,85)); frames[y]=d
    diagnostics(frames)
    # crude cross-year covariance (with corrected G3) under original public IDs
    # imported helper writes to public-design directory; explicitly preserve its
    # older audit and invoke only the corrected group model here.
    estimate_models(frames,[('G3_age_corrected',G3,'recent_test',YEARS)],OUT,pool_public=True,check_old=True)
    public_sensitivity(frames)
