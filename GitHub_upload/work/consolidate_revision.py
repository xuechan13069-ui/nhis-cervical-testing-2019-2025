"""Consolidate corrected, public-design results without overwriting prior phases."""
from pathlib import Path
import math
import shutil
import numpy as np
import pandas as pd
from scipy import stats
from analysis_phase1 import YEARS,MAP,known_no_cervical_cancer,screening_known,domains
from revision_analysis import G1,G2,G3,design_keys,centered_meat,holm_adjust

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'revision_results'
DEST=ROOT.parent/'outputs'/'Phase4'
RES=DEST/'results'; SCRIPTS=DEST/'scripts'
RES.mkdir(parents=True,exist_ok=True); SCRIPTS.mkdir(exist_ok=True)

def read(path): return pd.read_csv(SRC/path)

def write(d,name): d.to_csv(RES/name,index=False)

def detailed_flow():
    flow=[]; frames={}; insurance=[]
    for year in YEARS:
        h=MAP[year]['hyst']; e=MAP[year]['ever']; yy=str(year)[-2:]
        cols=['SEX_A','AGEP_A','CANEV_A','CERVICAN_A',h,e,'CERVICWHEN_A','WTFA_A','PSTRAT','PPSU','NOTCOV_A']
        d=pd.read_csv(ROOT/'raw'/str(year)/f'adult{yy}.csv',usecols=cols); d['year']=year
        d['hyst']=d[h]; d['known_no_cervical_cancer']=known_no_cervical_cancer(d); d['screening_known']=screening_known(d,e)
        d['recent_test']=d.CERVICWHEN_A.isin([1,2,3,4]).astype(float)
        d['underscreened']=(~np.where(d.AGEP_A.le(29),d.CERVICWHEN_A.isin([1,2,3]),d.CERVICWHEN_A.isin([1,2,3,4]))).astype(float)
        d['AGEP_A']=d.AGEP_A.where(d.AGEP_A.between(18,85)); frames[year]=d
        cancer_yes=d.CANEV_A.eq(1)&d.CERVICAN_A.eq(1)
        for g,dom in domains(d).items():
            age=d.SEX_A.eq(2)&(d.AGEP_A.between(71,85) if g==G3 else d.AGEP_A.between(21,65))
            can=age&d.known_no_cervical_cancer; hyst_known=can&d.hyst.isin([1,2]); desired=hyst_known&d.hyst.eq(1 if g==G2 else 2)
            row=dict(year=year,group=g,sample_adult_n=len(d),female_age_n=int(age.sum()),cervical_cancer_history_n=int((age&cancer_yes).sum()),cervical_cancer_status_unknown_n=int((age&~d.known_no_cervical_cancer&~cancer_yes).sum()),hyst_unknown_n=int((can&~d.hyst.isin([1,2])).sum()),other_hyst_status_n=int((hyst_known&~desired).sum()),screening_status_unknown_n=int((desired&~d.screening_known).sum()),analytic_n=int(dom.sum()),weighted_population=d.loc[dom,'WTFA_A'].sum())
            assert row['female_age_n']==sum(row[k] for k in ['cervical_cancer_history_n','cervical_cancer_status_unknown_n','hyst_unknown_n','other_hyst_status_n','screening_status_unknown_n','analytic_n'])
            flow.append(row)
            for cov,level in [(1,'Uninsured'),(2,'Insured')]:
                a=dom&d.NOTCOV_A.eq(cov); o='underscreened' if g==G1 else 'recent_test'
                insurance.append(dict(year=year,group=g,insurance=level,n=int(a.sum()),events=int(d.loc[a,o].sum()),weighted_population=d.loc[a,'WTFA_A'].sum()))
    write(pd.DataFrame(flow),'sample_flow_final.csv')
    write(pd.DataFrame(insurance),'insurance_cell_counts.csv')
    keys=design_keys(frames).assign(year=0).drop_duplicates(); rows=[]
    for g,o in [(G1,'underscreened'),(G2,'recent_test'),(G3,'recent_test')]:
        scores={}; est={}
        for year,d in frames.items():
            z=d.loc[domains(d)[g],[o,'PSTRAT','PPSU','WTFA_A']].copy(); p=np.average(z[o],weights=z.WTFA_A); est[year]=p
            z['lin']=z.WTFA_A*(z[o]-p)/z.WTFA_A.sum(); scores[year]=z.groupby(['PSTRAT','PPSU'],as_index=False).lin.sum()
        rr=[]
        for y,ref in [(2021,2019),(2023,2019),(2025,2019),(2025,2023)]:
            a=scores[y].merge(scores[ref],on=['PSTRAT','PPSU'],how='outer',suffixes=('_y','_ref')).fillna(0)
            a['lin']=a.lin_y-a.lin_ref; a['year']=0; diff=est[y]-est[ref]
            se=math.sqrt(centered_meat(a[['year','PSTRAT','PPSU','lin']],keys,['lin'])[0,0]); rr.append(dict(group=g,year=y,reference=ref,difference=diff,se=se,lcl=diff-1.96*se,ucl=diff+1.96*se,p=2*stats.norm.sf(abs(diff/se))))
        for r,p in zip(rr,holm_adjust([r['p'] for r in rr])): r['p_holm']=p; rows.append(r)
    write(pd.DataFrame(rows),'crude_contrasts_final.csv')

if __name__=='__main__':
    detailed_flow()
    main=read('primary_crude_full_design.csv'); old=read('age_corrected/older_age_crude.csv')
    main=pd.concat([main.loc[main.group.ne(G3)],old],ignore_index=True).sort_values(['group','year'])
    write(main[['group','year','n','weighted_population','estimate','se','lcl','ucl','df','full_psus','domain_psus']],'primary_crude_final.csv')
    for name in ['adjusted_margins','adjusted_contrasts','adjusted_trends','adjusted_associations','model_missingness']:
        d=read(f'public_design/{name}.csv'); corrected=read(f'age_corrected/{name}.csv')
        final=pd.concat([d.loc[d.model.ne('G3_full')],corrected],ignore_index=True)
        if name=='adjusted_associations':
            final['interpretation_status']='report_with_standard_cautions'
            sparse=final.model.eq('G3_age_corrected')&final.term.str.contains('T.Uninsured',regex=False)
            final.loc[sparse,'interpretation_status']='sparse_23_uninsured_5_events_do_not_highlight'
        write(final,f'{name}_final.csv')
    mapping={'hyst_prevalence.csv':'hyst_prevalence.csv','hyst_group_composition.csv':'hyst_group_composition.csv','type_refined/logical_classification_audit.csv':'type_aware_refined_crude_and_bounds.csv','type_aware_crude.csv':'type_aware_original_strict_audit.csv','age_corrected/older_thresholds.csv':'older_thresholds_corrected.csv','age_corrected/older_reason_sensitivity.csv':'older_reason_sensitivity_corrected.csv','age_corrected/older_flow.csv':'older_flow_corrected.csv','independent_glm_check.csv':'independent_glm_check_year_nested.csv','age_corrected/independent_glm_check.csv':'independent_glm_check_older_public_design.csv','age_corrected/missing_covariate_sensitivity.csv':'missing_covariate_sensitivity_final.csv','age_corrected/interactions.csv':'interactions_final.csv'}
    for source,target in mapping.items():
        if (SRC/source).exists(): shutil.copy2(SRC/source,RES/target)
    if (RES/'interactions_final.csv').exists():
        it=pd.read_csv(RES/'interactions_final.csv'); it['interpretation_status']='report_with_power_caution'
        sparse=it.group.eq(G3)&it.exposure.eq('insurance')
        it.loc[sparse,'interpretation_status']='not_reported_sparse_cells_zero_events_2025'
        it.loc[sparse,['wald_chi2','df','p_interaction']]=np.nan
        write(it,'interactions_final.csv')
    for name in ['analysis_phase1.py','adjusted_models.py','phase2_analysis.py','revision_analysis.py','type_aware_refinement.py','public_design_revision.py','older_age_correction.py','consolidate_revision.py']:
        shutil.copy2(ROOT/name,SCRIPTS/name)
    # Validate exactly that the corrected flow denominators agree with output.
    f=pd.read_csv(RES/'sample_flow_final.csv'); c=pd.read_csv(RES/'primary_crude_final.csv'); m=f.merge(c,on=['group','year'],validate='one_to_one'); assert (m.analytic_n==m.n).all()
    assert len(m)==12
    print('All 12 corrected group-year denominators match; final tables:',len(list(RES.glob('*.csv'))),flush=True)
