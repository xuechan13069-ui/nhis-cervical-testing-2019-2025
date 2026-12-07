"""V6.1: treat temporally timely explicit Pap=no and HPV=no as indeterminate.

No new model fits. Reference primary domain and harmonized definitions are unchanged.
Run in the original study workspace: python outputs/Phase11/scripts/phase11_dual_no_sensitivity.py
"""
from pathlib import Path
import argparse, sys, math, warnings
import pandas as pd
import numpy as np
from scipy.stats import norm

def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[3]);a=p.parse_args()
    root=a.workspace.resolve();sys.path.insert(0,str(root/'work'))
    from analysis_phase1 import harmonize,domains
    from revision_analysis import G1,full_mean
    from type_aware_refinement import classify
    warnings.filterwarnings('ignore',category=pd.errors.PerformanceWarning)
    base=root/'outputs'/'Phase11';out=base/'tables'; ev=base/'evidence'/'Phase11';ev.mkdir(parents=True,exist_ok=True)
    estimates=[];validation=[];strata={};summary=[]
    locked=pd.read_csv(out/'type_aware_refined_crude_and_bounds.csv').set_index('year')
    for y in [2019,2021,2025]:
        d=classify(harmonize(y).copy());g=domains(d)[G1];strata[y]=set(d.PSTRAT.unique())
        orig=g&d.type_aware_known
        # Timing outside the broad window resolves status regardless of test modality.
        flag=orig&d.underscreened.eq(0)&d.PAPTEST_A.eq(2)&d.HPVTEST_A.eq(2)
        assert d.loc[flag,'underscreened_type'].eq(1).all()
        assert d.loc[flag,'ever'].eq(1).all()
        alt=orig&~flag
        d['primary_domain']=g.astype(int);d['alt_classifiable']=alt.astype(int)
        d['flag_dual_no']=flag.astype(float);d['alt_indeterminate']=(g&~alt).astype(float)
        d['alt_type']=d.underscreened_type.fillna(0)
        d['alt_broad']=d.underscreened.astype(float)
        d['alt_gap']=(d.alt_type-d.alt_broad).astype(float)
        d['alt_bound_lower']=d.type_low_bound.where(~flag,0.).astype(float)
        d['alt_bound_upper']=d.type_high_bound.astype(float)
        assert (d.loc[alt,'alt_gap']>=0).all()
        assert not (alt&flag).any()
        assert d.loc[g,'alt_bound_lower'].le(d.loc[g,'alt_bound_upper']).all()
        yvals={}
        for k in ['flag_dual_no','alt_indeterminate','alt_type','alt_broad','alt_gap','alt_bound_lower','alt_bound_upper']:
            dom=alt if k in ['alt_type','alt_broad','alt_gap'] else g
            z=full_mean(d,dom,k)
            yvals[k]=z;estimates.append(dict(year=y,indicator=k,events=int(d.loc[dom,k].sum()),**z))
        assert abs(yvals['alt_type']['estimate']-yvals['alt_broad']['estimate']-yvals['alt_gap']['estimate'])<1e-12
        assert abs(locked.loc[y,'type_aware_lower_bound']-yvals['flag_dual_no']['estimate']-yvals['alt_bound_lower']['estimate'])<1e-12
        assert abs(locked.loc[y,'type_aware_upper_bound']-yvals['alt_bound_upper']['estimate'])<1e-12
        assert abs(yvals['alt_indeterminate']['estimate']-(yvals['alt_bound_upper']['estimate']-yvals['alt_bound_lower']['estimate']))<1e-12
        summary.append(dict(year=y,n_full=int(g.sum()),n_original_classifiable=int(orig.sum()),n_dual_no=int(flag.sum()),n_alt_classifiable=int(alt.sum()),dual_no_weighted=yvals['flag_dual_no']['estimate'],indeterminate_weighted=yvals['alt_indeterminate']['estimate'],original_gap=locked.loc[y,'type_aware_classifiable']-locked.loc[y,'broad_same_domain'],alt_gap=yvals['alt_gap']['estimate'],original_lower=locked.loc[y,'type_aware_lower_bound'],original_upper=locked.loc[y,'type_aware_upper_bound'],alt_lower=yvals['alt_bound_lower']['estimate'],alt_upper=yvals['alt_bound_upper']['estimate']))
        validation.append(d[['year','PSTRAT','PPSU','WTFA_A','primary_domain','alt_classifiable','flag_dual_no','alt_indeterminate','alt_type','alt_broad','alt_gap','alt_bound_lower','alt_bound_upper']].copy())
        print('Complete',y,flush=True)
    rows=pd.DataFrame(estimates);s=pd.DataFrame(summary);contrasts=[]
    assert not (strata[2019]&strata[2025])
    for k in ['alt_type','alt_broad']:
        q=rows[rows.indicator.eq(k)].set_index('year');old,new=q.loc[2019],q.loc[2025]
        diff=new.estimate-old.estimate;se=math.hypot(old.se,new.se)
        contrasts.append(dict(year=2025,reference=2019,indicator=k,estimate=diff,se=se,lcl=diff-1.96*se,ucl=diff+1.96*se,p_nominal=2*norm.sf(abs(diff/se))))
    c=pd.DataFrame(contrasts)
    s.to_csv(out/'v6_1_dual_no_summary.csv',index=False);rows.to_csv(out/'v6_1_dual_no_design_estimates.csv',index=False);c.to_csv(out/'v6_1_dual_no_endpoint_contrasts.csv',index=False)
    pd.concat(validation,ignore_index=True).to_csv(ev/'dual_no_validation_input.csv',index=False)
    print(s.to_string(index=False));print(c.to_string(index=False))
    print('PASS exact bounds, paired gaps and explicit dual-no flags; no regression fit.')

if __name__=='__main__':main()
