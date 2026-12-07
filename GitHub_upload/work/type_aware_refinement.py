"""Sensitivity preserving all logically classifiable outcomes and bounding unknowns."""
from pathlib import Path
import numpy as np
import pandas as pd
from analysis_phase1 import harmonize, domains
from revision_analysis import THREE, G1, full_mean, estimate_models

OUT=Path(__file__).resolve().parent/'revision_results'/'type_refined'
OUT.mkdir(exist_ok=True)

def classify(d):
    young=d.AGEP_A.le(29); older=~young; never=d.ever.eq(2)
    pap_yes=d.PAPTEST_A.eq(1); pap_no=d.PAPTEST_A.eq(2)
    hpv_yes=d.HPVTEST_A.eq(1); hpv_no=d.HPVTEST_A.eq(2)
    # The time/type question is about the last reported test; known evidence of
    # one guideline-compatible modality suffices when the other type is unknown.
    utd=(young & d.recent3 & pap_yes) | (older & ((d.recent3 & pap_yes) | (d.recent5 & hpv_yes)))
    notutd=never | (young & (~d.recent3 | pap_no)) | (older & ~d.recent5) | (older & d.recent5 & ~d.recent3 & hpv_no) | (older & d.recent3 & pap_no & hpv_no)
    assert not (utd & notutd).any()
    d['type_aware_known']=utd | notutd
    d['underscreened_type']=np.where(utd,0,np.where(notutd,1,np.nan))
    d['type_low_bound']=notutd.astype(float)
    d['type_high_bound']=(~utd).astype(float)
    return d

if __name__=='__main__':
    cols=['year','PSTRAT','PPSU','WTFA_A','SEX_A','AGEP_A','HHX','hyst','ever','known_no_cervical_cancer','screening_known','underscreened','recent_test','recent3','recent5','race_eth','education','insurance','usual_care','poverty_first','type_aware_known','PAPTEST_A','HPVTEST_A']
    frames={}; rows=[]
    for y in THREE:
        d=classify(harmonize(y)[cols].copy()); frames[y]=d
        domain=domains(d)[G1]; known=domain & d.type_aware_known
        main=full_mean(d,domain,'underscreened'); same=full_mean(d,known,'underscreened'); strict=full_mean(d,known,'underscreened_type'); low=full_mean(d,domain,'type_low_bound'); high=full_mean(d,domain,'type_high_bound')
        rows.append(dict(year=y,n_all=int(domain.sum()),n_known=int(known.sum()),unknown_weighted_fraction=1-strict['weighted_population']/main['weighted_population'],type_aware_classifiable=strict['estimate'],lcl=strict['lcl'],ucl=strict['ucl'],broad_same_domain=same['estimate'],broad_all=main['estimate'],type_aware_lower_bound=low['estimate'],type_aware_upper_bound=high['estimate']))
    pd.DataFrame(rows).to_csv(OUT/'logical_classification_audit.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    estimate_models(frames,[('G1_type_aware_refined',G1,'underscreened_type',THREE),('G1_broad_same_type_domain',G1,'underscreened',THREE)],OUT)
