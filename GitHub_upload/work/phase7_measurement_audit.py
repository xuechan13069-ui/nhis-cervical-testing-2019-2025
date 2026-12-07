"""Audit outcome-dependent hysterectomy routing and the excluded age buffer.
The direct-pathway restriction is descriptive only, not a bias correction.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from analysis_phase1 import YEARS,harmonize,domains
from revision_analysis import G2,full_mean
ROOT=Path(__file__).resolve().parent.parent; OUT=ROOT/'outputs'/'Phase7'/'tables'; OUT.mkdir(parents=True,exist_ok=True)
reasonvars={2019:'CERVICNOT_A',2021:'CERVICNOT1_A',2023:None,2025:'CERVICNOT1_A'}
route=[]; gap=[]; decomposition=[]
for yr in YEARS:
    d=harmonize(yr); agevalid=d.AGEP_A.between(18,85); female=d.SEX_A.eq(2)&agevalid
    g=domains(d)[G2]; r=reasonvars[yr]; pop=d.loc[g,'WTFA_A'].sum(); full=full_mean(d,g,'recent_test')
    route.append(dict(year=yr,pathway='all_reported_hysterectomy',reason_available=r is not None,**full))
    if r:
        auto=g&d[r].eq(8); direct=g&~d[r].eq(8)
        assert (d.loc[auto,'recent_test']==0).all(); assert (auto|direct).equals(g)
        # Verify questionnaire universe across all female ages, not just the study domain.
        reason8=female&d[r].eq(8)
        assert (d.loc[reason8,'hyst']==1).all()
        assert (~d.loc[reason8,'recent5']).all()
        d['route_auto']=d[r].eq(8).astype(float); ar=full_mean(d,g,'route_auto'); dr=full_mean(d,direct,'recent_test')
        route.append(dict(year=yr,pathway='reason_8_auto_classified',reason_available=True,**full_mean(d,auto,'recent_test')))
        route.append(dict(year=yr,pathway='direct_question_pathway_only',reason_available=True,**dr))
        reconstructed=(1-ar['estimate'])*dr['estimate']; assert abs(reconstructed-full['estimate'])<1e-12
        decomposition.append(dict(year=yr,reason_variable=r,all_group_n=full['n'],all_group_weighted_population=pop,auto_n=int(auto.sum()),auto_weighted_population=d.loc[auto,'WTFA_A'].sum(),auto_weighted_fraction=ar['estimate'],auto_fraction_lcl=ar['lcl'],auto_fraction_ucl=ar['ucl'],auto_recent_events=int(d.loc[auto,'recent_test'].sum()),direct_n=dr['n'],direct_weighted_population=dr['weighted_population'],direct_recent_prevalence=dr['estimate'],direct_recent_lcl=dr['lcl'],direct_recent_ucl=dr['ucl'],all_recent_prevalence=full['estimate'],reconstructed_prevalence=reconstructed,all_female_reason8_n=int(reason8.sum()),all_female_reason8_hyst_yes_n=int((reason8&d.hyst.eq(1)).sum())))
    else:
        decomposition.append(dict(year=yr,reason_variable='not collected',all_group_n=full['n'],all_group_weighted_population=pop,all_recent_prevalence=full['estimate']))
    for label,mask in [('age_66_70_all',female&d.AGEP_A.between(66,70)),('age_66_70_no_reported_hyst',female&d.AGEP_A.between(66,70)&d.hyst.eq(2)),('age_66_70_reported_hyst',female&d.AGEP_A.between(66,70)&d.hyst.eq(1)),('age_66_70_hyst_unknown',female&d.AGEP_A.between(66,70)&~d.hyst.isin([1,2])),('age_71plus_reported_hyst',female&d.AGEP_A.between(71,85)&d.hyst.eq(1))]:
        gap.append(dict(year=yr,population=label,n=int(mask.sum()),weighted_population=d.loc[mask,'WTFA_A'].sum()))
    print('Audited',yr,flush=True)
pd.DataFrame(route).to_csv(OUT/'hysterectomy_route_prevalence.csv',index=False)
pd.DataFrame(decomposition).to_csv(OUT/'hysterectomy_route_decomposition.csv',index=False)
pd.DataFrame(gap).to_csv(OUT/'excluded_age_population.csv',index=False)
print('Measurement audit complete')
