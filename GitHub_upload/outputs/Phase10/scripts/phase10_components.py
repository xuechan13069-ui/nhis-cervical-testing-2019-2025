"""V6: bounded, design-based descriptive component analyses (no new model fits).

Run from the study workspace: python outputs/Phase10/scripts/phase10_components.py
Requires original public-use NHIS data and the existing work/ harmonization code.
"""
from pathlib import Path
import argparse, sys, math, warnings
import numpy as np
import pandas as pd
from scipy.stats import norm

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[3])
    args=parser.parse_args(); root=args.workspace.resolve()
    sys.path.insert(0,str(root/'work'))
    from analysis_phase1 import YEARS, harmonize, domains
    from revision_analysis import G1, full_mean
    from type_aware_refinement import classify
    warnings.filterwarnings('ignore',category=pd.errors.PerformanceWarning)
    out=root/'outputs'/'Phase10'/'tables'; evidence=root/'outputs'/'Phase10'/'evidence'/'Phase10'
    evidence.mkdir(parents=True,exist_ok=True)
    component_rows=[]; reclass_rows=[]; validation=[]; strata={}
    comp_names=['never_tested','previously_tested_overdue','total_underscreened']
    reclass_names=['age21_29_recent_pap_no','age30_65_3to5_pap_yes_hpv_no','age30_65_3to5_other_hpv_no','age30_65_recent3_both_no','total_definition_gap']
    locked=pd.read_csv(out/'type_aware_refined_crude_and_bounds.csv').set_index('year')
    locked_main=pd.read_csv(out/'Table2_main_crude.csv')
    for y in YEARS:
        d=harmonize(y).copy(); strata[y]=set(d.PSTRAT.unique())
        g=domains(d)[G1]; d['primary_domain']=g.astype(int)
        d['age_band']=np.select([d.AGEP_A.between(21,29),d.AGEP_A.between(30,65)],['21-29','30-65'],default='other')
        d['never_tested']=d.ever.eq(2).astype(float)
        d['previously_tested_overdue']=(d.ever.eq(1)&d.underscreened.eq(1)).astype(float)
        d['total_underscreened']=d.underscreened.astype(float)
        assert (d.loc[g,'never_tested']+d.loc[g,'previously_tested_overdue']).eq(d.loc[g,'total_underscreened']).all()
        for band in ['all','21-29','30-65']:
            domain=g if band=='all' else g&d.age_band.eq(band)
            for k in comp_names:
                v=full_mean(d,domain,k)
                assert abs(v['estimate']-np.average(d.loc[domain,k],weights=d.loc[domain,'WTFA_A']))<1e-12
                component_rows.append(dict(year=y,age_band=band,component=k,events=int(d.loc[domain,k].sum()),**v))
            a=component_rows[-3:]; assert abs(a[0]['estimate']+a[1]['estimate']-a[2]['estimate'])<1e-12
        d['type_domain']=0
        for k in reclass_names: d[k]=0.0
        if y!=2023:
            d=classify(d); known=g&d.type_aware_known; d['type_domain']=known.astype(int)
            dis=d.underscreened.eq(0)&d.underscreened_type.eq(1)
            reverse=d.underscreened.eq(1)&d.underscreened_type.eq(0)
            assert not (known&reverse).any()
            young=d.AGEP_A.le(29); old=~young
            late=old&d.recent5&~d.recent3; early=old&d.recent3
            pap_yes=d.PAPTEST_A.eq(1); pap_no=d.PAPTEST_A.eq(2); hpv_no=d.HPVTEST_A.eq(2)
            assert (d.loc[known&dis&young,'PAPTEST_A']==2).all()
            assert (d.loc[known&dis&late,'HPVTEST_A']==2).all()
            assert (d.loc[known&dis&early,'PAPTEST_A']==2).all() and (d.loc[known&dis&early,'HPVTEST_A']==2).all()
            flags=[dis&young&pap_no, dis&late&pap_yes&hpv_no, dis&late&~pap_yes&hpv_no,dis&early&pap_no&hpv_no]
            for k,m in zip(reclass_names[:4],flags): d[k]=m.astype(float)
            d['total_definition_gap']=dis.astype(float)
            assert d.loc[known,reclass_names[:4]].sum(axis=1).eq(d.loc[known,'total_definition_gap']).all()
            total=full_mean(d,known,'total_definition_gap')
            assert abs(total['estimate']-(locked.loc[y,'type_aware_classifiable']-locked.loc[y,'broad_same_domain']))<1e-12
            for k in reclass_names:
                v=full_mean(d,known,k)
                reclass_rows.append(dict(year=y,component=k,events=int(d.loc[known,k].sum()),share_of_gap=v['estimate']/total['estimate'],**v))
            a=reclass_rows[-5:]; assert abs(sum(z['estimate'] for z in a[:-1])-a[-1]['estimate'])<1e-12
        validation.append(d[['year','PSTRAT','PPSU','WTFA_A','primary_domain','age_band','type_domain']+comp_names+reclass_names].copy())
        print('Completed',y,flush=True)
    comp=pd.DataFrame(component_rows); rc=pd.DataFrame(reclass_rows)
    main=locked_main[locked_main.group.eq(G1)].set_index('year')
    for y in YEARS:
        v=comp[(comp.year==y)&(comp.age_band=='all')& (comp.component=='total_underscreened')].iloc[0]
        assert abs(v.estimate-main.loc[y,'estimate'])<1e-12,(y,v.estimate,main.loc[y,'estimate'])
        sub=comp[(comp.year==y)&(comp.age_band!='all')&(comp.component=='total_underscreened')]
        assert abs(np.average(sub.estimate,weights=sub.weighted_population)-v.estimate)<1e-12
    # NCHS public design: 2025 uses a new, disjoint set of public strata.
    # Therefore its differences with 2019/2023 have zero design covariance.
    for ref in [2019,2023]: assert not (strata[ref]&strata[2025])
    contrasts=[]
    for ref in [2019,2023]:
        for band in ['all','21-29','30-65']:
            for k in comp_names:
                q=comp[(comp.age_band==band)&(comp.component==k)].set_index('year')
                a,b=q.loc[ref],q.loc[2025]
                est=b.estimate-a.estimate; se=math.hypot(a.se,b.se)
                contrasts.append(dict(year=2025,reference=ref,age_band=band,component=k,estimate=est,se=se,lcl=est-1.96*se,ucl=est+1.96*se,p_nominal=2*norm.sf(abs(est/se))))
    con=pd.DataFrame(contrasts)
    for k,group in con.groupby(['reference','age_band']):
        z=group.set_index('component').estimate
        assert abs(z['never_tested']+z['previously_tested_overdue']-z['total_underscreened'])<1e-12
    comp.to_csv(out/'v6_screening_components.csv',index=False)
    con.to_csv(out/'v6_screening_component_contrasts.csv',index=False)
    rc.to_csv(out/'v6_definition_gap_components.csv',index=False)
    # Public-use fields only, no person/household identifiers, for independent R survey validation.
    pd.concat(validation,ignore_index=True).to_csv(evidence/'composition_validation_input.csv',index=False)
    print('PASS: exact decomposition of locked totals, gap and weighted subgroup aggregation; 2025 strata disjoint')
    print(con[(con.reference==2023)&(con.component!='total_underscreened')][['age_band','component','estimate','lcl','ucl']].to_string(index=False))
    print(rc[['year','component','estimate','lcl','ucl','share_of_gap']].to_string(index=False))

if __name__=='__main__': main()
