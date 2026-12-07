"""NCHS public-use pooling: preserve PSTRAT/PPSU across survey years (2025
already renumbered). Recompute core adjusted and cross-year crude results.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy import stats
from analysis_phase1 import YEARS, harmonize, domains
from revision_analysis import G1,G2,G3,THREE,design_keys,centered_meat,estimate_models,holm_adjust
from type_aware_refinement import classify

OUT=Path(__file__).resolve().parent/'revision_results'/'public_design'
OUT.mkdir(exist_ok=True)

def crude_contrasts(frames):
    keys=design_keys(frames).assign(year=0).drop_duplicates()
    rows=[]
    for group,outcome in [(G1,'underscreened'),(G2,'recent_test'),(G3,'recent_test')]:
        est={}; scores={}
        for y,d in frames.items():
            z=d.loc[domains(d)[group],['PSTRAT','PPSU','WTFA_A',outcome]].copy()
            p=np.average(z[outcome],weights=z.WTFA_A); est[y]=p
            z['lin']=z.WTFA_A*(z[outcome]-p)/z.WTFA_A.sum()
            scores[y]=z.groupby(['PSTRAT','PPSU'],as_index=False).lin.sum()
        grp=[]
        for y,ref in [(2021,2019),(2023,2019),(2025,2019),(2025,2023)]:
            a=scores[y].merge(scores[ref],on=['PSTRAT','PPSU'],how='outer',suffixes=('_y','_ref')).fillna(0)
            a['lin']=a.lin_y-a.lin_ref; a['year']=0
            se=math.sqrt(centered_meat(a[['year','PSTRAT','PPSU','lin']],keys,['lin'])[0,0]); diff=est[y]-est[ref]
            grp.append(dict(group=group,year=y,reference=ref,difference=diff,se=se,lcl=diff-1.96*se,ucl=diff+1.96*se,p=2*stats.norm.sf(abs(diff/se))))
        for r,p in zip(grp,holm_adjust([r['p'] for r in grp])): r['p_holm']=p; rows.append(r)
    pd.DataFrame(rows).to_csv(OUT/'crude_contrasts.csv',index=False)

if __name__=='__main__':
    cols=['year','PSTRAT','PPSU','WTFA_A','SEX_A','AGEP_A','HHX','hyst','ever','known_no_cervical_cancer','screening_known','underscreened','recent_test','recent3','recent5','race_eth','education','insurance','usual_care','poverty_first','type_aware_known']
    frames={}
    for y in YEARS:
        d=harmonize(y)[cols+(['PAPTEST_A','HPVTEST_A'] if y!=2023 else [])].copy()
        frames[y]=classify(d) if y!=2023 else d
    crude_contrasts(frames)
    specs=[('G1_broad_full',G1,'underscreened',YEARS),('G2_full',G2,'recent_test',YEARS),('G3_full',G3,'recent_test',YEARS),('G1_type_aware_refined',G1,'underscreened_type',THREE),('G1_broad_same_type_domain',G1,'underscreened',THREE),('G2_exclude_2023',G2,'recent_test',THREE)]
    estimate_models(frames,specs,OUT,pool_public=True,check_old=False)
