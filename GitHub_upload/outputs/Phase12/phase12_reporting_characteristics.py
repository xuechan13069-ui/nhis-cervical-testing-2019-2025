"""Reporting-only STROBE characteristics for the locked cohorts. No inference or model fit."""
from pathlib import Path
import sys
import warnings
import pandas as pd
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root/'work'))
from analysis_phase1 import harmonize,domains,cat_poverty
from revision_analysis import G1,G3
from adjusted_models import age_category
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

groups={G1:'Routine age, 21–65 y',G3:'Older age, ≥71 y'}
spec={'race_eth':['Hispanic','NH White','NH Black','NH Asian','NH AIAN','NH Other/multiple','Unknown'],
      'education':['<High school','High school/GED','Some college/associate','Bachelor+','Unknown'],
      'insurance':['Insured','Uninsured','Unknown'], 'usual_care':['Yes','No','Unknown'],
      'age_cat':['21-29','30-39','40-49','50-65','71-74','75-79','80-84','85+']}
frames={g:[] for g in groups}; pay={g:[] for g in groups}; missing=[]
fixed=pd.read_csv(root/'outputs'/'Phase11'/'tables'/'Table1_main_flow.csv')
for year in [2019,2021,2023,2025]:
    base=harmonize(year); base['AGEP_A']=base.AGEP_A.where(base.AGEP_A.between(18,85))
    inc=pd.read_csv(root/'work'/'raw'/str(year)/f'adultinc{str(year)[-2:]}.csv',usecols=lambda x:x in ['HHX','POVRATTC_A','IMPNUM','IMPNUM_A'])
    impvar='IMPNUM' if year==2019 else 'IMPNUM_A'
    for g in groups:
        d=base.loc[domains(base)[g]].copy();d['age_cat']=age_category(d,g).astype(str)
        frames[g].append(d[['WTFA_A',*spec]].copy())
        # The ten completed income files contain different category counts, so describe
        # categories by the mean across completed datasets, without treating 10 replicates as 10 people.
        im=d[['HHX','WTFA_A']].merge(inc,on='HHX',how='left',validate='one_to_many')
        assert len(im)==10*len(d) and set(im[impvar])==set(range(1,11))
        im['poverty']=cat_poverty(im.POVRATTC_A)
        pay[g].append(im[[impvar,'WTFA_A','poverty']].rename(columns={impvar:'imputation'}))
        for var in spec:
            miss=(d[var].eq('Unknown') | d[var].eq('nan') | d[var].isna())
            missing.append(dict(group=groups[g],year=year,variable=var,n=len(d),missing_n=int(miss.sum())))
        missing.append(dict(group=groups[g],year=year,variable='income_after_imputation',n=len(d),missing_n=int(im.poverty.eq('Unknown').sum()/10)))
rows=[]
for g, expected in [(G1,34363),(G3,7455)]:
    d=pd.concat(frames[g],ignore_index=True); assert len(d)==expected
    w=d.WTFA_A.sum()
    for var,levels in spec.items():
        for v in levels:
            sel=d[var].eq(v); rows.append(dict(group=groups[g],variable=var,category=v,n=int(sel.sum()),weighted_pct=100*d.loc[sel,'WTFA_A'].sum()/w))
    inc=pd.concat(pay[g],ignore_index=True); assert len(inc)==10*expected
    for v in ['<=138% FPL','139-250% FPL','251-400% FPL','>400% FPL','Unknown']:
        sel=inc.poverty.eq(v); rows.append(dict(group=groups[g],variable='poverty_mi_mean',category=v,n=sel.sum()/10,weighted_pct=100*inc.loc[sel,'WTFA_A'].sum()/inc.WTFA_A.sum()))
    for var in [*spec,'poverty_mi_mean']:
        p=sum(x['weighted_pct'] for x in rows if x['group']==groups[g] and x['variable']==var)
        assert abs(p-100)<1e-7,(g,var,p)

out=pd.DataFrame(rows);out.to_csv(here/'JNO_sample_characteristics.csv',index=False)
pd.DataFrame(missing).to_csv(here/'JNO_covariate_missingness.csv',index=False)
labels={'age_cat':'Age, y','race_eth':'Race and ethnicity','education':'Education','insurance':'Insurance','usual_care':'Usual source of care','poverty_mi_mean':'Family income relative to FPL (MI mean)'}
lines=['### Panel C. Characteristics of the pooled analytic observations','', '| Characteristic | Ages 21–65, No. (weighted %) | Age ≥71, No. (weighted %) |','|---|---|---|']
for var, lab in labels.items():
    lines.append(f'| **{lab}** | | |')
    vals=out.loc[out.variable.eq(var),'category'].drop_duplicates()
    for v in vals:
        cells=[]
        for g in groups.values():
            q=out[(out.group.eq(g))&(out.variable.eq(var))&(out.category.eq(v))].iloc[0]
            if var=='age_cat' and q.n==0: cells.append('—');continue
            if var=='poverty_mi_mean':
                cells.append(f'— ({q.weighted_pct:.2f})'); continue
            cells.append(f'{q.n:,.0f} ({q.weighted_pct:.2f})')
        lines.append(f'| {v} | {cells[0]} | {cells[1]} |')
lines += ['', 'Counts and weighted percentages summarize the pooled annual analytic observations (n=34,363 and n=7,455). They are descriptive weighted mixtures of four annual populations, not unique persons or population totals. Unknown values are retained in the denominators. Income percentages are averages over 10 official completed datasets; counts are omitted because they vary across imputations. FPL, federal poverty level; MI, multiple imputation; NH, non-Hispanic; AIAN, American Indian or Alaska Native. Age categories outside a group are shown as not applicable. No comparisons or tests were performed.','', '### Panel D. Variable-specific annual missingness','', '| Group | Year | Race/ethnicity | Education | Insurance | Usual care | Income after MI |','|---|---|---:|---:|---:|---:|---:|']
miss=pd.DataFrame(missing)
for g in groups.values():
    for yr in [2019,2021,2023,2025]:
        m=miss[(miss.group.eq(g)) & (miss.year.eq(yr))].set_index('variable')
        vals=[str(m.loc[x,'missing_n']) for x in ['race_eth','education','insurance','usual_care','income_after_imputation']]
        lines.append('| '+ ' | '.join([g,str(yr),*vals])+' |')
lines += ['', 'Unweighted counts; categories may overlap across covariates. Age was required for eligibility; there is no missing analytic age. Income is described after the official imputations.','']
(here/'JNO_characteristics_reporting.md').write_text('\n'.join(lines),encoding='utf-8')
print('PASS: 34,363 and 7,455 locked analytic observations; category sums 100%; 10 income imputations; no model or test.')
