from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
from scipy import stats

from analysis_phase1 import YEARS, cat_poverty, domains, harmonize, survey_mean
from adjusted_models import FORMULA_BASE, age_category, load_income, pool_rubin


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase2_results"
OUT.mkdir(exist_ok=True)

SPECS = {
    "G1_underscreened_21_65_no_hyst": "underscreened",
    "G2_recent_21_65_hyst": "recent_test",
    "G3_recent_71plus_no_hyst": "recent_test",
}


def fit_modified_poisson_design(d: pd.DataFrame, outcome: str, rhs: str):
    X = patsy.dmatrix(rhs, d, return_type="dataframe")
    y = d[outcome].to_numpy(float)
    w = d.WTFA_A.to_numpy(float)
    w = w / np.mean(w)
    xm = X.to_numpy(float)
    beta = np.zeros(xm.shape[1])
    for _ in range(100):
        eta = np.clip(xm @ beta, -15, 8)
        mu = np.exp(eta)
        bread = xm.T @ ((w * mu)[:, None] * xm)
        score = xm.T @ (w * (y - mu))
        step = np.linalg.pinv(bread) @ score
        beta_new = beta + step
        if np.max(np.abs(step)) < 1e-9:
            beta = beta_new
            break
        beta = beta_new

    eta = np.clip(xm @ beta, -15, 8)
    mu = np.exp(eta)
    bread = xm.T @ ((w * mu)[:, None] * xm)
    scores = xm * (w * (y - mu))[:, None]
    score_df = pd.DataFrame(scores, columns=X.columns)
    score_df["stratum"] = d.year.astype(str).to_numpy() + "_" + d.PSTRAT.astype(str).to_numpy()
    score_df["psu"] = d.PPSU.to_numpy()
    psu = score_df.groupby(["stratum", "psu"], observed=True)[list(X.columns)].sum().reset_index()
    meat = np.zeros((xm.shape[1], xm.shape[1]))
    for _, g in psu.groupby("stratum", observed=True):
        m = len(g)
        if m <= 1:
            continue
        a = g[list(X.columns)].to_numpy()
        a = a - a.mean(axis=0)
        meat += m / (m - 1) * (a.T @ a)
    inv = np.linalg.pinv(bread)
    cov = inv @ meat @ inv
    return beta, cov, list(X.columns), X.design_info


def build_imp(base_by_year, group: str, imp: int, include_unknown: bool) -> pd.DataFrame:
    frames = []
    for year, base in base_by_year.items():
        d = base.loc[domains(base)[group]].copy()
        d = d.drop(columns=["POVRATTC_A"], errors="ignore").merge(
            load_income(year, imp), on="HHX", how="left", validate="one_to_one"
        )
        d["poverty"] = cat_poverty(d.poverty_ratio)
        d["age_cat"] = age_category(d, group)
        if not include_unknown:
            d = d[(d.race_eth != "Unknown") & (d.education != "Unknown") &
                  (d.insurance != "Unknown") & (d.usual_care != "Unknown") &
                  (d.poverty != "Unknown") & d.age_cat.notna()]
        else:
            d["age_cat"] = d.age_cat.astype("object").fillna("Unknown")
        d["year_index"] = d.year.map({2019: 0, 2021: 1, 2023: 2, 2025: 3}).astype(float)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def scalar_pool(estimates, variances):
    q = np.asarray(estimates, float)
    u = np.asarray(variances, float)
    qbar = float(q.mean())
    within = float(u.mean())
    between = float(np.var(q, ddof=1))
    total = within + (1 + 1 / len(q)) * between
    return qbar, total


def counterfactual_margin(d, beta, cov, design_info, year):
    nd = d.copy()
    nd["year"] = year
    X = np.asarray(patsy.build_design_matrices([design_info], nd)[0], float)
    mu = np.exp(np.clip(X @ beta, -15, 8))
    w = nd.WTFA_A.to_numpy(float)
    estimate = float(np.sum(w * mu) / np.sum(w))
    grad = np.sum((w * mu)[:, None] * X, axis=0) / np.sum(w)
    variance = float(grad @ cov @ grad)
    return estimate, variance, grad


def holm_adjust(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted


def adjusted_margins(base_by_year):
    margin_rows, contrast_rows, trend_rows, missing_rows = [], [], [], []
    contrast_pairs = [(2021, 2019), (2023, 2019), (2025, 2019), (2025, 2023)]
    rhs_linear = FORMULA_BASE.replace("C(year, Treatment(2019))", "year_index")

    for group, outcome in SPECS.items():
        imputation_fits = []
        linear_fits = []
        missing_fits = []
        for imp in range(1, 11):
            d = build_imp(base_by_year, group, imp, include_unknown=False)
            beta, cov, names, info = fit_modified_poisson_design(d, outcome, FORMULA_BASE)
            imputation_fits.append((d, beta, cov, names, info))
            lb, lc, ln, _ = fit_modified_poisson_design(d, outcome, rhs_linear)
            linear_fits.append((lb, lc, ln))

            dm = build_imp(base_by_year, group, imp, include_unknown=True)
            mb, mc, mn, _ = fit_modified_poisson_design(dm, outcome, FORMULA_BASE)
            missing_fits.append((mb, mc, mn))

        # Adjusted marginal prevalence and pairwise absolute differences.
        per_year = {year: [] for year in YEARS}
        per_grad = {year: [] for year in YEARS}
        for d, beta, cov, _, info in imputation_fits:
            for year in YEARS:
                est, var, grad = counterfactual_margin(d, beta, cov, info, year)
                per_year[year].append((est, var, cov))
                per_grad[year].append(grad)
        for year in YEARS:
            qbar, total = scalar_pool([x[0] for x in per_year[year]], [x[1] for x in per_year[year]])
            se = math.sqrt(max(total, 0.0))
            margin_rows.append({
                "group": group, "year": year, "n_model": len(imputation_fits[0][0]),
                "adjusted_prevalence": qbar, "se": se,
                "lcl": max(0, qbar - 1.96 * se), "ucl": min(1, qbar + 1.96 * se),
                "imputations": 10,
            })

        group_contrasts = []
        for year, ref in contrast_pairs:
            estimates, variances = [], []
            for i, (_, _, cov, _, _) in enumerate(imputation_fits):
                diff = per_year[year][i][0] - per_year[ref][i][0]
                gd = per_grad[year][i] - per_grad[ref][i]
                estimates.append(diff)
                variances.append(float(gd @ cov @ gd))
            qbar, total = scalar_pool(estimates, variances)
            se = math.sqrt(max(total, 0.0))
            z = qbar / se if se else np.nan
            group_contrasts.append({
                "group": group, "comparison": f"{year} vs {ref}", "year": year, "reference": ref,
                "absolute_difference": qbar, "se": se,
                "lcl": qbar - 1.96 * se, "ucl": qbar + 1.96 * se,
                "p": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan,
            })
        padj = holm_adjust([r["p"] for r in group_contrasts])
        for row, pa in zip(group_contrasts, padj):
            row["p_holm_within_group"] = float(pa)
            contrast_rows.append(row)

        # Linear 2-year trend, MI pooled.
        b, c, names = pool_rubin(linear_fits)
        idx = names.index("year_index")
        se = math.sqrt(max(c[idx, idx], 0.0))
        trend_rows.append({
            "group": group, "term": "per_2_year_interval", "log_pr": b[idx], "se": se,
            "adjusted_pr": math.exp(b[idx]), "lcl": math.exp(b[idx] - 1.96 * se),
            "ucl": math.exp(b[idx] + 1.96 * se),
            "p": float(2 * stats.norm.sf(abs(b[idx] / se))),
        })

        # Missing-covariate sensitivity: retain explicit Unknown categories.
        for label, fits in [("complete_case", [(x[1], x[2], x[3]) for x in imputation_fits]),
                            ("unknown_category", missing_fits)]:
            b, c, names = pool_rubin(fits)
            for year in (2021, 2023, 2025):
                needle = f"C(year, Treatment(2019))[T.{year}]"
                idx = names.index(needle)
                se = math.sqrt(max(c[idx, idx], 0.0))
                missing_rows.append({
                    "group": group, "method": label, "year": year, "reference": 2019,
                    "adjusted_pr": math.exp(b[idx]), "lcl": math.exp(b[idx] - 1.96 * se),
                    "ucl": math.exp(b[idx] + 1.96 * se),
                    "p": float(2 * stats.norm.sf(abs(b[idx] / se))),
                })

    pd.DataFrame(margin_rows).to_csv(OUT / "adjusted_marginal_prevalence_mi10.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(OUT / "adjusted_absolute_contrasts_mi10.csv", index=False)
    pd.DataFrame(trend_rows).to_csv(OUT / "adjusted_linear_trends_mi10.csv", index=False)
    pd.DataFrame(missing_rows).to_csv(OUT / "missing_covariate_sensitivity_mi10.csv", index=False)


def age_threshold_sensitivity(base_by_year):
    rows = []
    for year, d in base_by_year.items():
        common = (d.SEX_A == 2) & d.known_no_cervical_cancer & d.screening_known & (d.hyst == 2)
        for threshold in (66, 70, 71, 75):
            r = survey_mean(d, "recent_test", common & (d.AGEP_A >= threshold))
            r.update(year=year, threshold=threshold, definition="recent_test_within_5y_no_hyst")
            rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "older_age_threshold_sensitivity.csv", index=False)


def crude_absolute_contrasts():
    main = pd.read_csv(ROOT / "results" / "main_estimates.csv")
    rows = []
    pairs = [(2021, 2019), (2023, 2019), (2025, 2019), (2025, 2023)]
    for group, g in main.groupby("group"):
        group_rows = []
        lookup = g.set_index("year")
        for year, ref in pairs:
            diff = lookup.loc[year, "estimate"] - lookup.loc[ref, "estimate"]
            se = math.sqrt(lookup.loc[year, "se"] ** 2 + lookup.loc[ref, "se"] ** 2)
            z = diff / se
            group_rows.append({
                "group": group, "comparison": f"{year} vs {ref}", "year": year, "reference": ref,
                "absolute_difference": diff, "se": se, "lcl": diff - 1.96 * se,
                "ucl": diff + 1.96 * se, "p": float(2 * stats.norm.sf(abs(z))),
            })
        adj = holm_adjust([x["p"] for x in group_rows])
        for row, pa in zip(group_rows, adj):
            row["p_holm_within_group"] = float(pa)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "crude_absolute_contrasts.csv", index=False)


def computational_validation(base_by_year):
    # Independent direct weighted-ratio calculation and order-invariance checks.
    rows = []
    main = pd.read_csv(ROOT / "results" / "main_estimates.csv")
    for year, d in base_by_year.items():
        for group, outcome in SPECS.items():
            dom = domains(d)[group]
            x = d.loc[dom, [outcome, "WTFA_A"]].dropna()
            direct = float(np.average(x[outcome], weights=x.WTFA_A))
            reported = float(main.loc[(main.year == year) & (main.group == group), "estimate"].iloc[0])
            shuffled = x.sample(frac=1, random_state=year).reset_index(drop=True)
            shuffled_est = float(np.average(shuffled[outcome], weights=shuffled.WTFA_A))
            rows.append({
                "year": year, "group": group, "reported": reported, "direct_ratio": direct,
                "shuffled_ratio": shuffled_est, "max_abs_difference": max(abs(reported-direct), abs(direct-shuffled_est)),
                "pass_tolerance_1e_12": max(abs(reported-direct), abs(direct-shuffled_est)) < 1e-12,
            })
    pd.DataFrame(rows).to_csv(OUT / "computational_validation.csv", index=False)


def main():
    base_by_year = {y: harmonize(y) for y in YEARS}
    computational_validation(base_by_year)
    age_threshold_sensitivity(base_by_year)
    crude_absolute_contrasts()
    adjusted_margins(base_by_year)
    print("Phase 2 analysis complete")
    for path in sorted(OUT.glob("*.csv")):
        print(path.name, path.stat().st_size)


if __name__ == "__main__":
    main()
