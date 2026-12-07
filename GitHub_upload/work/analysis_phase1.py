from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
YEARS = (2019, 2021, 2023, 2025)

MAP = {
    2019: dict(ever="CERVICEV_A", hyst="HYSTEV_A", reason="CERREASON_A", educ="EDUC_A"),
    2021: dict(ever="CERVICEV1_A", hyst="HYSTEV1_A", reason="CERREASON1_A", educ="EDUCP_A"),
    2023: dict(ever="CERVICEV1_A", hyst="HYSTEV2_A", reason=None, educ="EDUCP_A"),
    2025: dict(ever="CERVICEV1_A", hyst="HYSTEV1_A", reason="CERREASON1_A", educ="EDUCP_A"),
}


def known_no_cervical_cancer(d: pd.DataFrame) -> pd.Series:
    return (d["CANEV_A"] == 2) | ((d["CANEV_A"] == 1) & (d["CERVICAN_A"] == 2))


def screening_known(d: pd.DataFrame, ever: str) -> pd.Series:
    return (d[ever] == 2) | ((d[ever] == 1) & d["CERVICWHEN_A"].isin([1, 2, 3, 4, 5, 6]))


def survey_mean(d: pd.DataFrame, y: str, domain: pd.Series | None = None) -> dict:
    if domain is None:
        domain = pd.Series(True, index=d.index)
    ok = domain & d[y].notna() & d["WTFA_A"].notna()
    x = d.loc[ok, [y, "WTFA_A", "PSTRAT", "PPSU"]].copy()
    p = float(np.sum(x.WTFA_A * x[y]) / np.sum(x.WTFA_A))
    denom = float(np.sum(x.WTFA_A))
    x["lin"] = x.WTFA_A * (x[y] - p) / denom
    psu = x.groupby(["PSTRAT", "PPSU"], observed=True).lin.sum().reset_index()
    var = 0.0
    strata_used = 0
    for _, g in psu.groupby("PSTRAT", observed=True):
        m = len(g)
        if m > 1:
            strata_used += 1
            var += m / (m - 1) * float(np.sum((g.lin - g.lin.mean()) ** 2))
    n_psu = len(psu)
    df = max(n_psu - strata_used, 1)
    se = math.sqrt(max(var, 0.0))
    q = stats.t.ppf(0.975, df)
    return {
        "n": int(len(x)),
        "events": int(x[y].sum()),
        "estimate": p,
        "se": se,
        "lcl": max(0.0, p - q * se),
        "ucl": min(1.0, p + q * se),
        "df": int(df),
        "psu": int(n_psu),
        "strata": int(strata_used),
    }


def survey_age_standardized(d: pd.DataFrame, y: str, domain: pd.Series) -> dict:
    # 2000 U.S. standard population, single-age sums from SEER Census P25-1130.
    standards = {(21, 34): 51_453_063, (35, 44): 44_659_185, (45, 65): 63_025_591}
    total_std = sum(standards.values())
    lin_parts = []
    estimate = 0.0
    n = 0
    events = 0
    for (lo, hi), pop in standards.items():
        dom = domain & d.AGEP_A.between(lo, hi) & d[y].notna()
        x = d.loc[dom, [y, "WTFA_A", "PSTRAT", "PPSU"]].copy()
        p = float(np.sum(x.WTFA_A * x[y]) / np.sum(x.WTFA_A))
        a = pop / total_std
        estimate += a * p
        n += len(x)
        events += int(x[y].sum())
        x["lin"] = a * x.WTFA_A * (x[y] - p) / x.WTFA_A.sum()
        lin_parts.append(x[["PSTRAT", "PPSU", "lin"]])
    z = pd.concat(lin_parts)
    psu = z.groupby(["PSTRAT", "PPSU"], observed=True).lin.sum().reset_index()
    var, strata_used = 0.0, 0
    for _, g in psu.groupby("PSTRAT", observed=True):
        m = len(g)
        if m > 1:
            strata_used += 1
            var += m / (m - 1) * float(np.sum((g.lin - g.lin.mean()) ** 2))
    df = max(len(psu) - strata_used, 1)
    se = math.sqrt(var)
    q = stats.t.ppf(0.975, df)
    return {"n": n, "events": events, "estimate": estimate, "se": se,
            "lcl": max(0.0, estimate - q * se), "ucl": min(1.0, estimate + q * se),
            "df": df, "psu": len(psu), "strata": strata_used}


def cat_race(d: pd.DataFrame) -> pd.Series:
    out = pd.Series("Unknown", index=d.index, dtype="object")
    out[d.HISP_A == 1] = "Hispanic"
    nh = d.HISP_A == 2
    out[nh & (d.RACEALLP_A == 1)] = "NH White"
    out[nh & (d.RACEALLP_A == 2)] = "NH Black"
    out[nh & (d.RACEALLP_A == 3)] = "NH Asian"
    out[nh & d.RACEALLP_A.isin([4, 5])] = "NH AIAN"
    out[nh & (d.RACEALLP_A == 6)] = "NH Other/multiple"
    return out


def cat_education(s: pd.Series) -> pd.Series:
    out = pd.Series("Unknown", index=s.index, dtype="object")
    out[s.isin([0, 1, 2])] = "<High school"
    out[s.isin([3, 4])] = "High school/GED"
    out[s.isin([5, 6, 7])] = "Some college/associate"
    out[s.isin([8, 9, 10, 11])] = "Bachelor+"
    return out


def cat_usual(d: pd.DataFrame) -> pd.Series:
    out = pd.Series("Unknown", index=d.index, dtype="object")
    out[(d.USUALPL_A == 2) | d.USPLKIND_A.isin([2, 3, 6])] = "No"
    out[d.USUALPL_A.isin([1, 3]) & d.USPLKIND_A.isin([1, 4, 5])] = "Yes"
    return out


def cat_insurance(s: pd.Series) -> pd.Series:
    return s.map({1: "Uninsured", 2: "Insured"}).fillna("Unknown")


def cat_poverty(s: pd.Series) -> pd.Series:
    out = pd.Series("Unknown", index=s.index, dtype="object")
    out[s <= 1.38] = "<=138% FPL"
    out[(s > 1.38) & (s <= 2.50)] = "139-250% FPL"
    out[(s > 2.50) & (s <= 4.00)] = "251-400% FPL"
    out[s > 4.00] = ">400% FPL"
    return out


def harmonize(year: int) -> pd.DataFrame:
    yy = str(year)[-2:]
    d = pd.read_csv(ROOT / "raw" / str(year) / f"adult{yy}.csv", low_memory=False)
    m = MAP[year]
    d["year"] = year
    d["hyst"] = d[m["hyst"]]
    d["ever"] = d[m["ever"]]
    d["reason"] = d[m["reason"]] if m["reason"] else np.nan
    d["known_no_cervical_cancer"] = known_no_cervical_cancer(d)
    d["screening_known"] = screening_known(d, m["ever"])
    d["recent3"] = d.CERVICWHEN_A.isin([1, 2, 3])
    d["recent5"] = d.CERVICWHEN_A.isin([1, 2, 3, 4])
    d["utd_harmonized"] = np.where(d.AGEP_A <= 29, d.recent3, d.recent5)
    d["underscreened"] = (~d.utd_harmonized).astype(float)
    d["recent_test"] = d.recent5.astype(float)
    d["routine_recent"] = (d.recent5 & (d.reason == 1)).astype(float) if m["reason"] else np.nan
    d["routine_no_followup_recent"] = (
        d.recent5 & (d.reason == 1) & (d.CERVICRES_A == 2)
    ).astype(float) if m["reason"] else np.nan
    if year != 2023:
        type_known = d.PAPTEST_A.isin([1, 2]) & d.HPVTEST_A.isin([1, 2])
        # Never-screened respondents have structurally missing test-type fields but a
        # known not-up-to-date status; type knowledge is only needed after any test.
        d["type_aware_known"] = (d["ever"] == 2) | ((d["ever"] == 1) & type_known)
        d["utd_type_aware"] = (
            ((d.AGEP_A <= 29) & d.recent3 & (d.PAPTEST_A == 1))
            | ((d.AGEP_A >= 30) & (((d.HPVTEST_A == 1) & d.recent5) | ((d.PAPTEST_A == 1) & d.recent3)))
        ).astype(float)
    else:
        d["type_aware_known"] = False
        d["utd_type_aware"] = np.nan
    d["race_eth"] = cat_race(d)
    d["education"] = cat_education(d[m["educ"]])
    d["insurance"] = cat_insurance(d.NOTCOV_A)
    d["usual_care"] = cat_usual(d)
    d["poverty_first"] = cat_poverty(d.POVRATTC_A)
    return d


def domains(d: pd.DataFrame) -> dict[str, pd.Series]:
    common = (d.SEX_A == 2) & d.known_no_cervical_cancer & d.screening_known
    return {
        "G1_underscreened_21_65_no_hyst": common & d.AGEP_A.between(21, 65) & (d.hyst == 2),
        "G2_recent_21_65_hyst": common & d.AGEP_A.between(21, 65) & (d.hyst == 1),
        "G3_recent_71plus_no_hyst": common & (d.AGEP_A >= 71) & (d.hyst == 2),
    }


def subgroup_results(d: pd.DataFrame, group: str, domain: pd.Series, outcome: str) -> list[dict]:
    results = []
    for var in ["race_eth", "education", "insurance", "usual_care", "poverty_first"]:
        for level in sorted(d.loc[domain, var].dropna().unique()):
            r = survey_mean(d, outcome, domain & (d[var] == level))
            r.update(year=int(d.year.iloc[0]), group=group, outcome=outcome, variable=var, level=str(level))
            results.append(r)
    return results


def qc_year(d: pd.DataFrame) -> dict:
    year = int(d.year.iloc[0])
    m = MAP[year]
    base = (d.SEX_A == 2) & d.AGEP_A.between(21, 65)
    known_cancer_no = d.known_no_cervical_cancer
    after_cancer = base & known_cancer_no
    after_hyst = after_cancer & (d.hyst == 2)
    after_screen = after_hyst & d.screening_known
    return {
        "year": year,
        "rows": len(d),
        "columns": len(d.columns),
        "female_21_65": int(base.sum()),
        "excluded_cervical_cancer_or_unknown": int((base & ~known_cancer_no).sum()),
        "excluded_hyst_yes_or_unknown": int((after_cancer & (d.hyst != 2)).sum()),
        "excluded_screening_unknown": int((after_hyst & ~d.screening_known).sum()),
        "cdc_style_final_n": int(after_screen.sum()),
        "hyst_var": m["hyst"],
        "ever_var": m["ever"],
        "reason_var": m["reason"],
        "pap_hpv_available": year != 2023,
        "reason_available": m["reason"] is not None,
        "psu": int(d.PPSU.nunique()),
        "strata": int(d.PSTRAT.nunique()),
        "weight_missing": int(d.WTFA_A.isna().sum()),
    }


def main() -> None:
    all_main, all_sens, all_subgroups, qc = [], [], [], []
    harmonized = []
    for year in YEARS:
        d = harmonize(year)
        harmonized.append(d)
        qc.append(qc_year(d))
        ds = domains(d)
        outcomes = {
            "G1_underscreened_21_65_no_hyst": "underscreened",
            "G2_recent_21_65_hyst": "recent_test",
            "G3_recent_71plus_no_hyst": "recent_test",
        }
        for group, domain in ds.items():
            outcome = outcomes[group]
            r = survey_mean(d, outcome, domain)
            r.update(year=year, group=group, outcome=outcome, definition="harmonized_main")
            all_main.append(r)
            all_subgroups.extend(subgroup_results(d, group, domain, outcome))

            if group.startswith("G1") and year != 2023:
                dom2 = domain & d.type_aware_known
                d["underscreened_type"] = 1 - d.utd_type_aware
                s = survey_mean(d, "underscreened_type", dom2)
                s.update(year=year, group=group, outcome="underscreened_type", definition="type_aware_known_types")
                all_sens.append(s)
            if not group.startswith("G1") and year != 2023:
                for outcome2, label in [
                    ("routine_recent", "routine_reason_only"),
                    ("routine_no_followup_recent", "routine_and_no_followup_required"),
                ]:
                    s = survey_mean(d, outcome2, domain)
                    s.update(year=year, group=group, outcome=outcome2, definition=label)
                    all_sens.append(s)

        # Exact CDC 2023 coverage replication, both as coverage and deficit.
        if year == 2023:
            dom = ds["G1_underscreened_21_65_no_hyst"]
            d["uptodate"] = 1 - d.underscreened
            cdc = survey_mean(d, "uptodate", dom)
            cdc.update(year=year, group="CDC_2023_replication", outcome="uptodate", definition="crude")
            all_sens.append(cdc)
            cdc_std = survey_age_standardized(d, "uptodate", dom)
            cdc_std.update(year=year, group="CDC_2023_replication", outcome="uptodate", definition="age_standardized_2000_US")
            all_sens.append(cdc_std)

    pd.DataFrame(all_main).to_csv(OUT / "main_estimates.csv", index=False)
    pd.DataFrame(all_sens).to_csv(OUT / "sensitivity_estimates.csv", index=False)
    pd.DataFrame(all_subgroups).to_csv(OUT / "subgroup_estimates.csv", index=False)
    pd.DataFrame(qc).to_csv(OUT / "qc_by_year.csv", index=False)
    # Compact variable audit from observed public-use data.
    audit = []
    for d in harmonized:
        y = int(d.year.iloc[0])
        names = [MAP[y]["ever"], "CERVICWHEN_A", MAP[y]["hyst"], MAP[y]["reason"],
                 "PAPTEST_A" if y != 2023 else None, "HPVTEST_A" if y != 2023 else None,
                 "CERVICRES_A" if y != 2023 else None, "WTFA_A", "PSTRAT", "PPSU"]
        for v in names:
            if v is None:
                continue
            vc = d[v].value_counts(dropna=False).sort_index()
            audit.append({"year": y, "variable": v, "dtype": str(d[v].dtype), "n_nonmissing": int(d[v].notna().sum()),
                          "n_missing": int(d[v].isna().sum()), "observed_values": json.dumps({str(k): int(vv) for k, vv in vc.items()})})
    pd.DataFrame(audit).to_csv(OUT / "variable_audit.csv", index=False)
    print(pd.DataFrame(all_main).to_string(index=False))
    print("\nSENSITIVITY\n", pd.DataFrame(all_sens).to_string(index=False))
    print("\nQC\n", pd.DataFrame(qc).to_string(index=False))


if __name__ == "__main__":
    main()
