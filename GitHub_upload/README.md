# NHIS cervical testing, 2019–2025: analysis code

Version 1.0.0. Reproducibility materials for the study of cervical cancer underscreening at routine screening ages and recent testing at older ages using the 2019, 2021, 2023, and 2025 National Health Interview Survey (NHIS). The scripts apply the locked analysis specification; the accompanying CSV files are aggregated reference estimates, not original survey microdata. No manuscript, individual-level dataset, identifiers, credentials, or private correspondence is included.

## Data and environment

Obtain the freely accessible Sample Adult and ten family-income imputation files from the [National Center for Health Statistics](https://www.cdc.gov/nchs/nhis/documentation/). `inputs_manifest.json` specifies the eight input archives, official download URLs, and SHA-256 checksums of the copies used. `fetch_inputs.py` downloads only those archives and extracts the intended CSVs into `work/raw/<year>/`; a mismatch stops execution. The data themselves and associated rights are governed by NCHS terms, not this repository's MIT code license. See the annual documentation for weights, variance identifiers, variables and questionnaire routing.

The reference Python environment is 3.12.10 with the packages in `requirements.txt`; R 4.6.2 with `survey` 4.5 and `mitools` 2.7 was used for independent verification. Equivalent later versions may produce small numerical differences. Execute commands from the extracted repository root. Create an isolated Python environment and install requirements, and install R packages if needed using `install.packages(c("survey", "mitools"))` in R. Long survey model and bootstrap runs can take substantial time and memory.

## Reproduce

```text
python -m pip install -r requirements.txt
python fetch_inputs.py

# Primary harmonized data, full influence-function variance, and all 10 income imputations.
python work/phase6_inference.py --bootstrap 250
python work/phase6_extra.py
Rscript work/phase6_independent_survey.R work/phase6_results
Rscript work/phase6_independent_survey.R work/phase6_results extras
Rscript work/phase6_mi_pool.R work/phase6_results
Rscript work/phase6_mi_pool.R work/phase6_results/extra
python work/phase6_finalize.py

# Other design-based and classification checks.
python work/phase7_measurement_audit.py
python outputs/Phase8/scripts/phase8_additions.py
python outputs/Phase10/scripts/phase10_components.py
Rscript outputs/Phase10/scripts/phase10_validate_survey.R outputs/Phase10
python outputs/Phase11/scripts/phase11_dual_no_sensitivity.py
Rscript outputs/Phase11/scripts/phase11_validate_survey.R outputs/Phase11
python outputs/Phase12/phase12_reporting_characteristics.py

# Redraw the two principal figures after the descriptive component script has run.
python outputs/Phase10/scripts/phase10_figures.py
```

For additional older-age thresholds, clinical indication, and missing-covariate checks run `python work/older_age_correction.py` after obtaining the input data. Older development-stage helper modules are included because the final scripts import them; their direct main functions are not substituted for final Phase 6 or Phase 10/11 inference. `work/phase6_finalize.py` performs numerical comparisons against the independent R results; the saved aggregate reference tables under `verification/` provide comparison checkpoints for the locked statistical results. The aggregate tables in `outputs/Phase10/tables/` and `outputs/Phase11/tables/` are required inputs for the paired-component assertion checks and the figures. Full individual-level intermediate files created locally, including compact and validation input CSVs, must not be uploaded or redistributed.

## Scope

- Two principal groups: ages 21–65 without reported hysterectomy and ages 71 or older without reported hysterectomy; excluded cervical cancer history and indeterminate ascertainment as specified in the code.
- Test-type information is not available in 2023. Type-aware comparisons are restricted to 2019, 2021 and 2025; alternate treatment of explicit dual-negative responses is an exploratory sensitivity analysis.
- All estimates concern reported survey responses, not adjudicated clinical overscreening or causal effects.
- Bootstrap, independent R verification and finite design degree-of-freedom comparisons were conducted in the original study workspace; this release preserves the scripts and reference summaries, and does not assert that a clean end-to-end rebuild was run on every operating system.

## License

Original analysis code is available under the MIT license (see `LICENSE`). Public NHIS source data are not part of the license or this release.
