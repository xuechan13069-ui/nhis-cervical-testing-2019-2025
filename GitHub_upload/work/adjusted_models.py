from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
from scipy import stats

from analysis_phase1 import ROOT, OUT, YEARS, harmonize, domains, cat_poverty


FORMULA_BASE = (
    "C(year, Treatment(2019)) + C(age_cat) + "
    "C(race_eth, Treatment('NH White')) + C(education, Treatment('Bachelor+')) + "
    "C(insurance, Treatment('Insured')) + C(usual_care, Treatment('Yes')) + "
    "C(poverty, Treatment('>400% FPL'))"
)


def age_category(d: pd.DataFrame, group: str) -> pd.Series:
    if group.startswith("G3"):
        return pd.cut(d.AGEP_A, [70, 74, 79, 84, 200], labels=["71-74", "75-79", "80-84", "85+"])
    return pd.cut(d.AGEP_A, [20, 29, 39, 49, 65], labels=["21-29", "30-39", "40-49", "50-65"])


def fit_modified_poisson(d: pd.DataFrame, outcome: str, rhs: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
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
    return beta, cov, list(X.columns)


def pool_rubin(fits: list[tuple[np.ndarray, np.ndarray, list[str]]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    names = fits[0][2]
    if any(f[2] != names for f in fits):
        raise RuntimeError("Model columns differed across imputations")
    betas = np.stack([f[0] for f in fits])
    within = np.mean(np.stack([f[1] for f in fits]), axis=0)
    between = np.cov(betas, rowvar=False, ddof=1)
    total = within + (1 + 1 / len(fits)) * between
    return betas.mean(axis=0), total, names


def wald_terms(beta: np.ndarray, cov: np.ndarray, names: list[str], needles: list[str]) -> tuple[float, int, float]:
    idx = [i for i, n in enumerate(names) if all(x in n for x in needles)]
    if not idx:
        return float("nan"), 0, float("nan")
    b = beta[idx]
    v = cov[np.ix_(idx, idx)]
    stat = float(b.T @ np.linalg.pinv(v) @ b)
    return stat, len(idx), float(stats.chi2.sf(stat, len(idx)))


def load_income(year: int, imp: int) -> pd.DataFrame:
    yy = str(year)[-2:]
    x = pd.read_csv(ROOT / "raw" / str(year) / f"adultinc{yy}.csv")
    impvar = "IMPNUM" if year == 2019 else "IMPNUM_A"
    return x.loc[x[impvar] == imp, ["HHX", "POVRATTC_A"]].rename(columns={"POVRATTC_A": "poverty_ratio"})


def build_imp(base_by_year: dict[int, pd.DataFrame], group: str, outcome: str, imp: int) -> pd.DataFrame:
    frames = []
    for year, base in base_by_year.items():
        dom = domains(base)[group]
        d = base.loc[dom].copy()
        d = d.drop(columns=["POVRATTC_A"], errors="ignore").merge(load_income(year, imp), on="HHX", how="left", validate="one_to_one")
        d["poverty"] = cat_poverty(d.poverty_ratio)
        d["age_cat"] = age_category(d, group)
        # Adjusted models use complete, classifiable covariates; descriptive tables
        # retain explicit unknown categories.
        d = d[(d.race_eth != "Unknown") & (d.education != "Unknown") &
              (d.insurance != "Unknown") & (d.usual_care != "Unknown") &
              (d.poverty != "Unknown") & d.age_cat.notna()]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def results_table(beta: np.ndarray, cov: np.ndarray, names: list[str], group: str, model: str) -> list[dict]:
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    rows = []
    for n, b, s in zip(names, beta, se):
        if n == "Intercept":
            continue
        rows.append({
            "group": group,
            "model": model,
            "term": n,
            "adjusted_pr": math.exp(float(b)),
            "lcl": math.exp(float(b - 1.96 * s)),
            "ucl": math.exp(float(b + 1.96 * s)),
            "p": float(2 * stats.norm.sf(abs(b / s))) if s > 0 else float("nan"),
        })
    return rows


def main() -> None:
    base_by_year = {y: harmonize(y) for y in YEARS}
    specs = {
        "G1_underscreened_21_65_no_hyst": "underscreened",
        "G2_recent_21_65_hyst": "recent_test",
        "G3_recent_71plus_no_hyst": "recent_test",
    }
    rows, tests = [], []
    for group, outcome in specs.items():
        fits = []
        for imp in range(1, 11):
            d = build_imp(base_by_year, group, outcome, imp)
            fits.append(fit_modified_poisson(d, outcome, FORMULA_BASE))
        beta, cov, names = pool_rubin(fits)
        rows.extend(results_table(beta, cov, names, group, "main_effects_mi10"))

        for exposure, interaction_rhs, needle in [
            ("insurance", FORMULA_BASE + " + C(year, Treatment(2019)):C(insurance, Treatment('Insured'))", ["C(year", ":C(insurance", "T.Uninsured"]),
            ("usual_care", FORMULA_BASE + " + C(year, Treatment(2019)):C(usual_care, Treatment('Yes'))", ["C(year", ":C(usual_care", "T.No"]),
        ]:
            int_fits = []
            for imp in range(1, 11):
                d = build_imp(base_by_year, group, outcome, imp)
                int_fits.append(fit_modified_poisson(d, outcome, interaction_rhs))
            ib, ic, inn = pool_rubin(int_fits)
            stat, df, p = wald_terms(ib, ic, inn, needle)
            tests.append({"group": group, "exposure": exposure, "wald_chi2": stat, "df": df, "p_interaction": p})
    pd.DataFrame(rows).to_csv(OUT / "adjusted_prevalence_ratios_mi10.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "year_interaction_tests_mi10.csv", index=False)
    print(pd.DataFrame(tests).to_string(index=False))
    keep = pd.DataFrame(rows)
    print(keep[keep.term.str.contains("Uninsured|usual_care|poverty|year", case=False)].to_string(index=False))


if __name__ == "__main__":
    main()
