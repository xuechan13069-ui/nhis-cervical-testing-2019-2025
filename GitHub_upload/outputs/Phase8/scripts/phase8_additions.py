"""Reproduce the V4 descriptive additions without refitting locked models.

Run: python outputs/Phase8/scripts/phase8_additions.py --workspace <study workspace>
The workspace must contain work/raw and the original harmonization scripts.
"""
import argparse
from pathlib import Path
import sys
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    root = args.workspace.resolve()
    sys.path.insert(0, str(root / 'work'))
    from analysis_phase1 import YEARS, harmonize
    from revision_analysis import full_mean
    out = root / 'outputs' / 'Phase8' / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    hyst = []
    for year in YEARS:
        d = harmonize(year)
        age = d.SEX_A.eq(2) & d.AGEP_A.between(71, 85)
        known = age & d.hyst.isin([1, 2])
        unknown = age & ~d.hyst.isin([1, 2])
        d['hyst_yes'] = d.hyst.eq(1).astype(float)
        d['hyst_unknown'] = unknown.astype(float)
        r = full_mean(d, known, 'hyst_yes')
        u = full_mean(d, age, 'hyst_unknown')
        assert r['n'] + unknown.sum() == age.sum()
        assert abs(r['estimate'] - d.loc[known & d.hyst.eq(1), 'WTFA_A'].sum() / r['weighted_population']) < 1e-12
        hyst.append(dict(year=year, n_before_hyst_classification=int(age.sum()),
                         hyst_yes_n=int((known & d.hyst.eq(1)).sum()),
                         hyst_no_n=int((known & d.hyst.eq(2)).sum()),
                         hyst_unknown_n=int(unknown.sum()),
                         weighted_population_all=u['weighted_population'],
                         hyst_unknown_weighted_fraction=u['estimate'],
                         hyst_unknown_lcl=u['lcl'], hyst_unknown_ucl=u['ucl'], **r))
    pd.DataFrame(hyst).to_csv(out / 'older_hysterectomy_prevalence_v4.csv', index=False)

    margins = pd.read_csv(out / 'preferred_logistic_full_margins.csv')
    b = margins[margins.model.eq('G1_broad_same_type_domain')].set_index('year')
    t = margins[margins.model.eq('G1_type_aware')].set_index('year')
    crude = pd.read_csv(out / 'type_aware_refined_crude_and_bounds.csv').set_index('year')
    assert b.index.equals(t.index) and set(b.index) == {2019, 2021, 2025}
    comp = pd.DataFrame({'broad_crude': crude.broad_same_domain,
                         'type_aware_crude': crude.type_aware_classifiable,
                         'broad_adjusted': b.estimate, 'broad_adjusted_lcl': b.lcl,
                         'broad_adjusted_ucl': b.ucl, 'type_aware_adjusted': t.estimate,
                         'type_aware_adjusted_lcl': t.lcl, 'type_aware_adjusted_ucl': t.ucl})
    comp['crude_gap_pp'] = 100 * (comp.type_aware_crude - comp.broad_crude)
    comp['adjusted_gap_pp'] = 100 * (comp.type_aware_adjusted - comp.broad_adjusted)
    comp.to_csv(out / 'same_sample_definition_comparison_v4.csv')
    rows = []
    for scale in ['crude', 'adjusted']:
        change = {k: 100 * (comp.loc[2025, f'{k}_{scale}'] - comp.loc[2019, f'{k}_{scale}']) for k in ['broad', 'type_aware']}
        min_gap = comp[f'{scale}_gap_pp'].min()
        assert min_gap > max(change.values())
        rows.append(dict(scale=scale, broad_change_pp=change['broad'], type_aware_change_pp=change['type_aware'], minimum_within_year_gap_pp=min_gap))
    pd.DataFrame(rows).to_csv(out / 'definition_endpoint_contrast_v4.csv', index=False)
    lower = crude.loc[2025, 'type_aware_lower_bound']
    upper = crude.loc[2019, 'type_aware_upper_bound']
    assert lower > upper
    print(pd.DataFrame(hyst)[['year','n','hyst_yes_n','hyst_unknown_n','estimate','lcl','ucl','hyst_unknown_weighted_fraction']].to_string(index=False))
    print(comp[['crude_gap_pp','adjusted_gap_pp']].to_string())
    print(pd.DataFrame(rows).to_string(index=False))
    print(f'Extreme assignment estimate difference: {100*(lower-upper):.4f} pp')


if __name__ == '__main__':
    main()
