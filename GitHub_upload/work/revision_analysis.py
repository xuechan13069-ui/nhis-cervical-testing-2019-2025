"""Revision analyses: type-aware trajectories, hysterectomy/flow audit, and
independent GLM + full-design domain variance check. No original outputs changed.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
from analysis_phase1 import YEARS, MAP, harmonize, domains, survey_mean
from adjusted_models import FORMULA_BASE, pool_rubin
from phase2_analysis import build_imp, fit_modified_poisson_design, counterfactual_margin, scalar_pool, holm_adjust

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'revision_results'
OUT.mkdir(exist_ok=True)
G1='G1_underscreened_21_65_no_hyst'
G2='G2_recent_21_65_hyst'
G3='G3_recent_71plus_no_hyst'
THREE = (2019, 2021, 2025)


def design_keys(frames):
    return pd.concat([d[['year','PSTRAT','PPSU']] for d in frames.values()]).drop_duplicates().sort_values(['year','PSTRAT','PPSU'])


def centered_meat(scores, keys, cols):
    psu = keys.merge(scores, on=['year','PSTRAT','PPSU'], how='left', validate='one_to_one').fillna(0)
    meat = np.zeros((len(cols), len(cols)))
    for _, g in psu.groupby(['year','PSTRAT']):
        a = g[cols].to_numpy(float, copy=True); m = len(a)
        if m < 2:
            raise ValueError('Singleton stratum in full design')
        a -= a.mean(axis=0)
        meat += (m/(m-1)) * a.T @ a
    return meat


def independent_fit(d, outcome, rhs, keys, pool_public=False):
    X = patsy.dmatrix(rhs, d, return_type='dataframe')
    x = X.to_numpy(float); y = d[outcome].to_numpy(float)
    w = d.WTFA_A.to_numpy(float); w = w / w.mean()
    fit = sm.GLM(y, x, family=sm.families.Poisson(), freq_weights=w).fit(maxiter=100, tol=1e-11)
    if not fit.converged:
        raise RuntimeError('GLM did not converge')
    beta = np.asarray(fit.params); mu = np.exp(x @ beta)
    bread = x.T @ ((w * mu)[:, None]*x)
    score = pd.DataFrame(x*(w*(y-mu))[:,None], columns=list(X.columns))
    score[['year','PSTRAT','PPSU']] = d[['year','PSTRAT','PPSU']].to_numpy()
    if pool_public:
        score['year']=0
    score = score.groupby(['year','PSTRAT','PPSU'], as_index=False)[list(X.columns)].sum()
    inv = np.linalg.pinv(bread)
    cov = inv @ centered_meat(score, keys, list(X.columns)) @ inv
    return beta, cov, list(X.columns), X.design_info


def full_mean(d, domain, outcome):
    keys = design_keys({int(d.year.iloc[0]):d})
    a = d.loc[domain & d[outcome].notna(), ['year','PSTRAT','PPSU','WTFA_A',outcome]].copy()
    pop = a.WTFA_A.sum(); p = np.average(a[outcome], weights=a.WTFA_A)
    a['lin'] = a.WTFA_A*(a[outcome]-p)/pop
    psu = a.groupby(['year','PSTRAT','PPSU'], as_index=False).lin.sum()
    se = math.sqrt(centered_meat(psu, keys, ['lin'])[0,0]); df = len(keys)-keys.groupby(['year','PSTRAT']).ngroups
    q=stats.t.ppf(.975, df)
    return dict(n=len(a), weighted_population=pop, estimate=p, se=se, lcl=max(0,p-q*se), ucl=min(1,p+q*se), full_psus=len(keys), domain_psus=len(psu), df=df)


def audit(frames):
    rows=[]; hyst=[]; comps=[]; crude=[]; type_rows=[]
    for yr,d in frames.items():
        female=d.SEX_A.eq(2); eligible=female & d.AGEP_A.between(21,65)
        d['hyst_yes']=d.hyst.eq(1).astype(float)
        for label, target in [('female_21_65',eligible),('female_21_65_no_cervical_cancer',eligible & d.known_no_cervical_cancer)]:
            known=target & d.hyst.isin([1,2]); r=full_mean(d,known,'hyst_yes')
            r.update(year=yr,denominator=label,hyst_yes_n=int((known & d.hyst.eq(1)).sum()),n_before_hyst_classification=int(target.sum()),hyst_unknown_n=int((target & ~d.hyst.isin([1,2])).sum()),hyst_unknown_weighted_fraction=d.loc[target & ~d.hyst.isin([1,2]),'WTFA_A'].sum()/d.loc[target,'WTFA_A'].sum())
            hyst.append(r)
        for g, dom in domains(d).items():
            age=female & (d.AGEP_A.ge(71) if g==G3 else d.AGEP_A.between(21,65))
            cancer=age & d.known_no_cervical_cancer
            hknown=cancer & d.hyst.isin([1,2]); hdesired=hknown & d.hyst.eq(1 if g==G2 else 2)
            before=cancer & d.hyst.isin([1,2]); outcome='underscreened' if g==G1 else 'recent_test'
            r=full_mean(d,dom,outcome); old=survey_mean(d,outcome,dom)
            crude.append(dict(year=yr,group=g,**r,old_se=old['se'],old_domain_psus=old['psu']))
            cc=dom & d.race_eth.ne('Unknown') & d.education.ne('Unknown') & d.insurance.ne('Unknown') & d.usual_care.ne('Unknown')
            rows.append(dict(year=yr,group=g,sample_adult_n=len(d),female_age_n=int(age.sum()),excluded_cancer_or_unknown=int((age & ~d.known_no_cervical_cancer).sum()),excluded_hyst_unknown=int((cancer & ~d.hyst.isin([1,2])).sum()),excluded_other_hyst_status=int((hknown & ~hdesired).sum()),excluded_screening_unknown=int((hdesired & ~d.screening_known).sum()),analytic_n=int(dom.sum()),weighted_population=r['weighted_population'],nonincome_covariate_unknown_n=int((dom & ~cc).sum()),nonincome_covariate_unknown_w_fraction=d.loc[dom & ~cc,'WTFA_A'].sum()/r['weighted_population']))
            if g==G2:
                for var in ['race_eth','education','insurance','usual_care']:
                    for lev in sorted(d.loc[dom,var].unique()):
                        comps.append(dict(year=yr,variable=var,level=lev,n=int((dom & d[var].eq(lev)).sum()),weighted_fraction=d.loc[dom & d[var].eq(lev),'WTFA_A'].sum()/r['weighted_population']))
                for lo,hi in [(21,29),(30,39),(40,49),(50,65)]:
                    v=dom & d.AGEP_A.between(lo,hi)
                    comps.append(dict(year=yr,variable='age',level=f'{lo}-{hi}',n=int(v.sum()),weighted_fraction=d.loc[v,'WTFA_A'].sum()/r['weighted_population']))
            if g==G1 and yr in THREE:
                d['underscreened_type']=1-d.utd_type_aware
                td=dom & d.type_aware_known
                t=full_mean(d,td,'underscreened_type'); broad_same=full_mean(d,td,'underscreened')
                type_rows.append(dict(year=yr,**t,broad_same_domain=broad_same['estimate'],broad_all_domain=r['estimate'],type_unknown_n=int((dom & ~d.type_aware_known).sum()),type_unknown_weighted_fraction=d.loc[dom & ~d.type_aware_known,'WTFA_A'].sum()/r['weighted_population']))
    for name, data in [('sample_flow',rows),('hyst_prevalence',hyst),('hyst_group_composition',comps),('primary_crude_full_design',crude),('type_aware_crude',type_rows)]:
        pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False)


def estimate_models(frames, specs=None, out=OUT, pool_public=False, check_old=True):
    if specs is None:
        specs=[('G1_broad_full',G1,'underscreened',YEARS),('G2_full',G2,'recent_test',YEARS),('G3_full',G3,'recent_test',YEARS),('G1_type_aware',G1,'underscreened_type',THREE),('G2_exclude_2023',G2,'recent_test',THREE)]
    margins=[]; contrasts=[]; trends=[]; checks=[]; miss=[]; associations=[]
    for label,g,outcome,yrs in specs:
        active={y:frames[y] for y in yrs}; keys=design_keys(active)
        if pool_public:
            keys=keys.assign(year=0).drop_duplicates()
        fits=[]; linear=[]; oldfits=[]
        for imp in range(1,11):
            d=build_imp(active,g,imp,False)
            if label.startswith('G1_type_aware') or label=='G1_broad_same_type_domain': d=d.loc[d.type_aware_known].copy()
            b,c,ns,di=independent_fit(d,outcome,FORMULA_BASE,keys,pool_public)
            fits.append((d,b,c,ns,di))
            lb,lc,ln,_=independent_fit(d,outcome,FORMULA_BASE.replace('C(year, Treatment(2019))','year_index'),keys,pool_public)
            linear.append((lb,lc,ln))
            if check_old:
                ob,oc,on,_=fit_modified_poisson_design(d,outcome,FORMULA_BASE)
                assert ns==on
                oldfits.append((ob,oc,on))
                checks.append(dict(model=label,imputation=imp,n=len(d),full_psus=len(keys),model_psus=len(d[['year','PSTRAT','PPSU']].drop_duplicates()),max_abs_beta_diff=np.max(np.abs(b-ob)),max_abs_se_diff=np.max(np.abs(np.sqrt(np.diag(c))-np.sqrt(np.diag(oc))))))
            for yr in yrs:
                n=len(d.loc[d.year.eq(yr)]); domain=domains(active[yr])[g]; denom=int(domain.sum())
                if label.startswith('G1_type_aware') or label=='G1_broad_same_type_domain': denom=int((domain & active[yr].type_aware_known).sum())
                miss.append(dict(model=label,year=yr,imputation=imp,n_descriptive=denom,n_complete=n,excluded_n=denom-n))
        by={yr:[] for yr in yrs}
        for d,b,c,ns,di in fits:
            for yr in yrs: by[yr].append(counterfactual_margin(d,b,c,di,yr))
        for yr in yrs:
            est,var=scalar_pool([v[0] for v in by[yr]],[v[1] for v in by[yr]]); se=math.sqrt(var)
            margins.append(dict(model=label,year=yr,n_model=len(fits[0][0]),estimate=est,se=se,lcl=est-1.96*se,ucl=est+1.96*se))
        pairs=[(y,2019) for y in yrs if y!=2019]+[(2025,yrs[-2])]
        rr=[]
        for yr,ref in pairs:
            q=[]; u=[]
            for i, (_,_,cov,_,_) in enumerate(fits):
                a,_,ga=by[yr][i]; b,_,gb=by[ref][i]; delta=ga-gb
                q.append(a-b);u.append(delta@cov@delta)
            est,var=scalar_pool(q,u);se=math.sqrt(var)
            rr.append(dict(model=label,year=yr,reference=ref,difference=est,se=se,lcl=est-1.96*se,ucl=est+1.96*se,p=2*stats.norm.sf(abs(est/se))))
        for r,p in zip(rr,holm_adjust([r['p'] for r in rr])): r['p_holm']=p; contrasts.append(r)
        b,c,ns=pool_rubin(linear); i=ns.index('year_index'); se=math.sqrt(c[i,i]); v=b[i]
        trends.append(dict(model=label,aPR_per_2y=math.exp(v),lcl=math.exp(v-1.96*se),ucl=math.exp(v+1.96*se),p=2*stats.norm.sf(abs(v/se))))
        b,c,ns=pool_rubin([(x[1],x[2],x[3]) for x in fits]); oc=pool_rubin(oldfits)[1] if check_old else None
        for i,term in enumerate(ns):
            se=math.sqrt(c[i,i]); associations.append(dict(model=label,term=term,aPR=math.exp(b[i]),lcl=math.exp(b[i]-1.96*se),ucl=math.exp(b[i]+1.96*se),se=se,old_se=math.sqrt(oc[i,i]) if oc is not None else np.nan,p=2*stats.norm.sf(abs(b[i]/se))))
        print('Completed',label,flush=True)
    for name, data in [('adjusted_margins',margins),('adjusted_contrasts',contrasts),('adjusted_trends',trends),('independent_glm_check',checks),('model_missingness',miss),('adjusted_associations',associations)]:
        if data: pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)


if __name__=='__main__':
    keep=['year','PSTRAT','PPSU','WTFA_A','SEX_A','AGEP_A','HHX','hyst','known_no_cervical_cancer','screening_known','underscreened','recent_test','race_eth','education','insurance','usual_care','poverty_first','type_aware_known','utd_type_aware']
    frames={y:harmonize(y)[keep].copy() for y in YEARS}
    audit(frames)
    estimate_models(frames)
    print('Revision analyses complete',flush=True)
